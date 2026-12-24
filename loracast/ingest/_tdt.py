"""Greedy TDT inference over independent overlapping windows on one Apple GPU."""

import subprocess
import time

import mlx.core as mx
import numpy as np
from parakeet_mlx import from_pretrained, tokenizer
from parakeet_mlx.alignment import (
    AlignedToken,
    merge_longest_common_subsequence,
    merge_longest_contiguous,
    tokens_to_sentences,
)
from parakeet_mlx.audio import get_logmel


class BatchASR:
    def __init__(self, model_dir, *, chunk=48, overlap=6, batch=48):
        if batch < 1 or chunk < 1 or not 0 < overlap < chunk:
            raise ValueError("invalid batch or window size")
        mx.set_cache_limit(1400 * 1024**2)
        model = from_pretrained(str(model_dir), dtype=mx.bfloat16)
        mx.eval(model.parameters())
        self.model = model
        self.chunk = chunk
        self.overlap = overlap
        self.batch = batch
        self.embedding = model.decoder.prediction["embed"]
        self.layers = model.decoder.prediction["dec_rnn"].lstm
        self.vocab = model.vocabulary
        self.blank = len(self.vocab)
        self.dt = model.time_ratio
        self.durations = mx.array(model.durations, dtype=mx.int32)
        self.step = mx.compile(self._advance)

    def _advance(self, encoded, lengths, time_index, previous, consecutive, state):
        # For each independent window, a blank symbol keeps the last nonblank state.
        word = self.embedding(mx.minimum(previous, self.blank - 1))
        word = mx.where((previous == self.blank)[:, None], mx.zeros_like(word), word)
        pending = []
        for layer, (hidden, cell) in zip(self.layers, state, strict=True):
            hidden_out, cell_out = layer(word[:, None, :], hidden, cell)
            word = hidden_out[:, 0, :]
            pending.append((word, cell_out[:, 0, :]))
        frames = encoded[
            mx.arange(encoded.shape[0]), mx.minimum(time_index, encoded.shape[1] - 1)
        ]
        z = frames + self.model.joint.pred(word)
        for layer in self.model.joint.joint_net:
            z = layer(z)
        logits = z[:, : self.blank + 1]
        token = mx.argmax(logits, axis=-1).astype(mx.int32)
        duration = self.durations[mx.argmax(z[:, self.blank + 1 :], axis=-1)]
        emit = (token != self.blank) & (time_index < lengths)
        confidence = mx.max(mx.softmax(logits, axis=-1), axis=-1).astype(mx.float32)
        updated = [
            (mx.where(emit[:, None], a, h), mx.where(emit[:, None], b, c))
            for (a, b), (h, c) in zip(pending, state, strict=True)
        ]
        symbol = mx.where(emit, token, previous)
        repeats = mx.where(duration == 0, consecutive + 1, 0)
        forced = repeats >= (self.model.max_symbols or 20)
        next_pos = time_index + duration + forced.astype(mx.int32)
        repeats = mx.where(forced, 0, repeats)
        visible = mx.where(emit, token, -1)
        return next_pos, symbol, repeats, updated, visible, duration, confidence

    def decode(self, features, lengths):
        n, frames = features.shape[:2]
        lengths = lengths.astype(mx.int32)
        encoded = self.model.joint.enc(features)
        state = [
            (
                mx.zeros((n, l.hidden_size), dtype=features.dtype),
                mx.zeros((n, l.hidden_size), dtype=features.dtype),
            )
            for l in self.layers
        ]
        pos = mx.zeros((n,), dtype=mx.int32)
        prev = mx.full((n,), self.blank, dtype=mx.int32)
        repeats = mx.zeros_like(pos)
        mx.eval(encoded, state, lengths)
        batches = []
        for _ in range(1 + frames * (self.model.max_symbols or 20) // 32):
            results = []
            for _ in range(32):
                old = pos
                pos, prev, repeats, state, token, duration, conf = self.step(
                    encoded, lengths, pos, prev, repeats, state
                )
                results.append(
                    mx.stack(
                        [
                            old.astype(mx.float32),
                            token.astype(mx.float32),
                            duration.astype(mx.float32),
                            conf,
                        ],
                        axis=1,
                    )
                )
            values = mx.stack(results, axis=0)
            batches.append(values)
            mx.eval(values, pos, prev, repeats, state)
            if bool(mx.all(pos >= lengths)):
                break
        else:
            raise ValueError("decoder did not finish")
        seq = np.array(mx.concatenate(batches, axis=0))
        result = []
        for b in range(n):
            all_steps = seq[:, b, :]
            valid = all_steps[all_steps[:, 1] >= 0]
            result.append(
                [
                    AlignedToken(
                        id=int(token),
                        start=float(start) * self.dt,
                        duration=float(dur) * self.dt,
                        confidence=float(cf),
                        text=tokenizer.decode([int(token)], self.vocab),
                    )
                    for start, token, dur, cf in valid
                ]
            )
        return result

    def transcribe(self, path, pcm=None, verbose=False):
        t = time.monotonic()
        sr = self.model.preprocessor_config.sample_rate
        if pcm is None:
            pcm = read_pcm(path)
        if sr != 16000:
            raise ValueError("expected 16 kHz input")
        wave = mx.array(pcm).astype(mx.float32) / 32768.0
        seconds = len(wave) / sr
        if seconds < 200:
            result = self.model.transcribe(
                path, chunk_duration=120.0, overlap_duration=8.0
            )
            return [
                dict(
                    text=s.text.strip(),
                    start=round(s.start, 3),
                    end=round(s.end, 3),
                    confidence=round(s.confidence, 4),
                )
                for s in result.sentences
                if s.text.strip()
            ], seconds
        mx.eval(wave)
        width = sr * self.chunk
        stride = sr * (self.chunk - self.overlap)
        starts = list(range(0, max(1, len(wave) - self.overlap * sr), stride))
        merged = []
        times = [time.monotonic() - t, 0, 0, 0]
        for base in range(0, len(starts), self.batch):
            offsets = starts[base : base + self.batch]
            mels = []
            t0 = time.monotonic()
            for start in offsets:
                x = wave[start : start + width]
                if len(x) < width:
                    x = mx.pad(x, [(0, width - len(x))])
                mels.append(get_logmel(x, self.model.preprocessor_config))
            mel = mx.concatenate(mels, axis=0).astype(mx.bfloat16)
            mx.eval(mel)
            t1 = time.monotonic()
            # Larger decoder batches reduce serial work. Keep the original
            # encoder windows to avoid the vendor's unequal convolution splits.
            if mel.shape[0] <= 48:
                features, lengths = self.model.encoder(mel)
            else:
                encoded_batches = []
                for idx in range(0, mel.shape[0], 48):
                    encoding = self.model.encoder(mel[idx : idx + 48])
                    mx.eval(*encoding)
                    encoded_batches.append(encoding)
                features, lengths = [
                    mx.concatenate(tensors, axis=0)
                    for tensors in zip(*encoded_batches, strict=True)
                ]
            mx.eval(features, lengths)
            t2 = time.monotonic()
            parts = self.decode(features, lengths)
            t3 = time.monotonic()
            times[1] += t1 - t0
            times[2] += t2 - t1
            times[3] += t3 - t2
            for start, items in zip(offsets, parts, strict=True):
                for item in items:
                    item.start += start / sr
                    item.end = item.start + item.duration
                items = [item for item in items if item.start < seconds]
                if not items:
                    continue
                if not merged:
                    merged = items
                elif merged[-1].end < items[0].start - 0.5:
                    merged += items
                else:
                    try:
                        merged = merge_longest_contiguous(
                            merged, items, overlap_duration=self.overlap
                        )
                    except RuntimeError:
                        merged = merge_longest_common_subsequence(
                            merged, items, overlap_duration=self.overlap
                        )
        sentences = tokens_to_sentences(merged)
        lines = [
            dict(
                text=s.text.strip(),
                start=round(s.start, 3),
                end=round(s.end, 3),
                confidence=round(s.confidence, 4),
            )
            for s in sentences
            if s.text.strip()
        ]
        if verbose:
            print("read,mel,encoder,decoder", [round(x, 3) for x in times], flush=True)
        return lines, seconds


def read_pcm(path):
    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            "2",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=120,
    )
    return np.frombuffer(result.stdout, dtype=np.int16)


if __name__ == "__main__":
    import contextlib
    import json
    import sys
    from pathlib import Path

    with contextlib.redirect_stdout(sys.stderr):
        model = BatchASR(Path(sys.argv[1]))
        segments, duration = model.transcribe(Path(sys.argv[2]))
    print(json.dumps({"segments": segments, "duration": duration}, allow_nan=False))
