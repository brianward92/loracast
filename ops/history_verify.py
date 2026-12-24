"""Audit a closed RSS snapshot, its selected inputs and its primary results."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import closing, nullcontext
from pathlib import Path

from loracast.extract.run import load_spec, parse_pairs, utc_now
from loracast.ingest.adapters import RSSHTMLAdapter
from loracast.ingest.db import connect_readonly
from loracast.ingest.parakeet import MODEL as SPEECH_MODEL
from loracast.ingest.parakeet import REVISION as SPEECH_REVISION
from loracast.ingest.registry import load_registry
from loracast.ingest.selection import _instant, select_episodes
from loracast.ingest.syndicated import FORMATS, parse_payload

MODEL = "claude-opus-5-6"
EFFORT = "xhigh"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def skipped_episodes(work):
    """Episodes this batch could not obtain, as {id: reason}. See history_add."""
    path = work / "skipped.json"
    return json.loads(path.read_text()) if path.exists() else {}


def captured(work, source):
    slug = source["slug"]
    xml = (work / "feeds" / f"{slug}.xml").read_text(encoding="utf-8-sig")
    channel = ET.fromstring(xml).find("channel")
    require(channel is not None, "RSS channel missing")
    require(
        not any(
            link.get("rel") == "next"
            for link in channel.findall("{http://www.w3.org/2005/Atom}link")
        ),
        "paginated feed requires a complete snapshot",
    )
    items = channel.findall("item")
    seeds = RSSHTMLAdapter().discover(source, xml)
    require(items and len(items) == len(seeds), f"{slug} incomplete snapshot")
    return seeds


def snapshot(work, *, registered=None):
    expected = {}
    sources = load_registry(work / "history/registry.toml")["sources"]
    entries = {source["slug"]: captured(work, source) for source in sources}
    for source in sources:
        for seed in select_episodes(
            source, entries[source["slug"]], entries.__getitem__
        ):
            require(seed.episode_id not in expected, "duplicate episode in snapshot")
            expected[seed.episode_id] = seed
    require(expected, "empty snapshot")
    if registered is not None:
        check_boundaries(work, registered, sources, entries, expected)
    return expected


def check_boundaries(work, registered, sources, entries, expected):
    """Recompute history from the active editorial rules, including peer feeds."""
    live = {source["slug"]: source for source in load_registry(registered)["sources"]}
    selection = {
        "published_since",
        "exclude_duplicates_from",
        "exclude_description_prefixes",
        "exclude_title_prefixes",
        "exclude_episode_ids",
    }

    def identity(source):
        return {k: v for k, v in source.items() if k not in selection}

    def peer(slug):
        if slug not in entries:
            entries[slug] = captured(work, live[slug])
        return entries[slug]

    eligible = set()
    for staged in sources:
        slug = staged["slug"]
        require(slug in live, "source is not registered")
        current = live[slug].copy()
        require(identity(current) == identity(staged), "registered source mismatch")
        require("published_since" in current, "registered source lacks a cutoff")
        cutoff = _instant(current.pop("published_since"))
        for seed in select_episodes(current, entries[slug], peer):
            require(seed.published_at, "missing historical publication date")
            if _instant(seed.published_at) < cutoff:
                eligible.add(seed.episode_id)
    require(eligible == expected.keys(), "history differs from registered selection")


def checked_file(root, raw, slug, episode):
    require(raw, "missing path")
    path = Path(raw)
    require(path.is_file() and not path.is_symlink(), "missing file or symbolic link")
    require(
        path.resolve().is_relative_to(root)
        and path.parent.name == slug
        and path.stem == episode,
        "file path is outside the expected episode",
    )
    require(path.stat().st_size, "empty file")
    return path


def verify_source(root, ep, audio_hash, check_audio):
    slug, key = ep["podcast_slug"], ep["episode_id"]
    canonical = checked_file(root, ep["transcript_path"], slug, key)
    metadata = checked_file(root, ep["transcript_metadata_path"], slug, key)
    artifact = checked_file(root, ep["artifact_path"], slug, key)
    meta = json.loads(metadata.read_text())
    require(
        meta.get("language", "en") == ep["selected_language"],
        "transcript language mismatch",
    )
    require(
        canonical.resolve() == root / "transcripts" / slug / f"{key}.txt",
        "wrong transcript path",
    )
    require(
        metadata.resolve() == root / "transcript_metadata" / slug / f"{key}.json",
        "wrong metadata path",
    )
    for field in (
        "episode_id",
        "podcast_slug",
        "content_hash",
        "artifact_path",
        "audio_path",
        "transcript_source_type",
        "transcript_source_url",
    ):
        require(meta[field] == ep[field], f"metadata mismatch {field}")
    require(
        ep["raw_path"] == str(artifact)
        and ep["selected_path"] == str(canonical)
        and ep["transcript_source_type"] == ep["selected_type"]
        and ep["audio_path"] == ep["selected_audio"]
        and ep["selected_url"] == ep["transcript_source_url"],
        "selected source mismatch",
    )
    text = canonical.read_text(encoding="utf-8")
    digest = hashlib.sha1(text.removesuffix("\n").encode()).hexdigest()
    require(
        ep["selected_hash"] == digest == ep["content_hash"],
        "canonical content hash mismatch",
    )
    if ep["transcript_source_type"] in {"asr_faster_whisper", "asr_parakeet_mlx"}:
        audio = checked_file(root, ep["audio_path"], slug, key)
        speech = json.loads(artifact.read_text())
        require(
            speech.get("language", "en") == ep["selected_language"],
            "speech language mismatch",
        )
        if ep["transcript_source_type"] == "asr_parakeet_mlx":
            require(
                speech.get("model") == SPEECH_MODEL
                and speech.get("revision") == SPEECH_REVISION,
                "unexpected local speech model",
            )
        require(
            audio_hash and audio_hash == speech["audio_sha256"], "audio record mismatch"
        )
        require(
            "\n".join(seg["text"] for seg in speech["segments"]).strip()
            == text.strip(),
            "ASR replay mismatch",
        )
        require(
            ep["is_machine_generated"] and meta["is_machine_generated"],
            "ASR origin missing",
        )
        if check_audio:
            with audio.open("rb") as stream:
                require(
                    audio_hash == hashlib.file_digest(stream, "sha256").hexdigest(),
                    "audio checksum mismatch",
                )
    elif ep["transcript_source_type"] == "rss_transcript":
        mime = next(m for m, ext in FORMATS.items() if artifact.suffix == "." + ext)
        replay = parse_payload(
            artifact.read_text(), mime, duration=ep["duration_seconds"]
        )
        require(replay.strip() == text.strip(), "feed transcript replay mismatch")
    else:
        raise ValueError("unexpected transcript method in staged run")
    return hashlib.sha256(text.encode()).hexdigest()


def verify_result(path, ep, digest, prompt, reviews):
    if path.suffix == ".jsonl":
        lines = path.read_text(encoding="utf-8").splitlines()
        require(1 <= len(lines) <= 10, "bad number of pairs")
        records = [json.loads(line) for line in lines]
        source = records[0]["source"]
        questions = set()
        for line, record in zip(lines, records, strict=True):
            require(
                record["source"] == source and len(parse_pairs(line)) == 1,
                "invalid pair or mixed provenance",
            )
            q = " ".join(record["messages"][0]["content"].casefold().split())
            require(q not in questions, "duplicate question in episode")
            questions.add(q)
        n = len(lines)
    else:
        source = json.loads(path.read_text())
        receipt = reviews.get(ep["episode_id"], {})
        require(
            receipt.get("sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
            and receipt.get("note", "").strip(),
            "empty reply needs review",
        )
        n = 0
    require(
        source["episode_id"] == ep["episode_id"]
        and source["podcast_slug"] == ep["podcast_slug"],
        "incorrect episode attribution",
    )
    require(
        source["model"] == MODEL
        and source["effort"] == EFFORT
        and source["backend"] == "cli",
        "incorrect extraction configuration",
    )
    require(
        {m.split("[")[0] for m in source["resolved_models"]} == {MODEL},
        "unexpected resolved model",
    )
    require(
        source["transcript_sha256"] == digest and source["prompt_sha256"] == prompt,
        "extraction input mismatch",
    )
    require(
        source.get("run_id") and source["started_at"] <= source["written_at"],
        "missing run provenance",
    )
    return n, source.get("usage") or {}


def verify(work, root=None, *, check_audio=False, registered=False, connection=None):
    work = work.resolve()
    root = (root or work / "history/podcasts").resolve()
    registry = root.parent / "registry.toml" if registered else None
    require(
        not registered or root != work / "history/podcasts", "live library required"
    )
    expected = snapshot(work, registered=registry)
    later = {}
    scope = sorted({e.podcast_slug for e in expected.values()})
    stats = {slug: Counter() for slug in scope}
    skipped = skipped_episodes(work)
    require(skipped.keys() <= expected.keys(), "unknown skipped episode")
    prompt = hashlib.sha256(load_spec().encode()).hexdigest()
    reviews_file = work / "empty-review.json"
    reviews = json.loads(reviews_file.read_text()) if reviews_file.exists() else {}
    errors, usage = [], Counter()
    handle = (
        nullcontext(connection)
        if connection is not None
        else closing(connect_readonly(root / "state.sqlite3"))
    )
    with handle as db:
        require(
            db.execute("PRAGMA quick_check").fetchone()[0] == "ok",
            "SQLite integrity failure",
        )
        marks = ",".join("?" for _ in scope)
        episodes = {
            r["episode_id"]: dict(r)
            for r in db.execute(
                f"""
            SELECT e.*, t.artifact_path, t.transcript_path AS selected_path, t.audio_path AS selected_audio,
                t.transcript_source_type AS selected_type, t.transcript_source_url AS selected_url,
                t.content_hash AS selected_hash, t.is_machine_generated, t.language AS selected_language
            FROM episodes e LEFT JOIN episode_transcripts t USING(episode_id)
            WHERE e.podcast_slug IN ({marks})""",
                scope,
            )
        }
        if root == work / "history/podcasts":
            require(
                db.execute("SELECT count(*) FROM episodes").fetchone()[0]
                == len(expected),
                "unexpected staged rows",
            )
        if registered:
            starts = {
                s["slug"]: _instant(s["published_since"])
                for s in load_registry(registry)["sources"]
                if s["slug"] in scope
            }
            for key in episodes.keys() - expected.keys():
                ep = episodes.pop(key)
                slug = ep["podcast_slug"]
                require(
                    ep["published_at"] and _instant(ep["published_at"]) >= starts[slug],
                    "unexpected historical row",
                )
                later[key] = slug
        for key in skipped:
            stats[expected.pop(key).podcast_slug]["skipped"] += 1
            if root == work / "history/podcasts":
                episodes.pop(key, None)
        require(
            episodes.keys() == expected.keys(),
            "snapshot and database episode IDs differ",
        )
        hashes = dict(
            db.execute(
                "SELECT episode_id,content_hash FROM transcript_attempts WHERE "
                "attempt_type='audio_archive' AND outcome='success' ORDER BY id"
            )
        )
    for key, seed in expected.items():
        ep, stat = episodes[key], stats[seed.podcast_slug]
        stat["total"] += 1
        try:
            require(
                ep["podcast_slug"] == seed.podcast_slug
                and ep["guid"] == seed.guid
                and ep["published_at"] == seed.published_at,
                "wrong release",
            )
            if ep["pull_status"] != "transcript_ready":
                stat["pending_transcript"] += 1
                continue
            digest = verify_source(root, ep, hashes.get(key), check_audio)
            stat[ep["transcript_source_type"]] += 1
            folder = root / "training_examples" / seed.podcast_slug
            files = [
                f
                for f in (folder / (key + ".jsonl"), folder / (key + ".empty.json"))
                if f.exists()
            ]
            if not files:
                stat["pending_extraction"] += 1
                continue
            require(
                len(files) == 1 and not files[0].is_symlink(),
                "duplicate or linked output",
            )
            n, tokens = verify_result(files[0], ep, digest, prompt, reviews)
            usage.update(tokens)
            stat["ok" if n else "empty"] += 1
            stat["pairs"] += n
        except (OSError, LookupError, ValueError, TypeError, StopIteration) as exc:
            errors.append({"id": key, "error": str(exc)[:200] or type(exc).__name__})
    for slug in scope:
        for path in (root / "training_examples" / slug).glob("*"):
            if path.name.endswith((".jsonl", ".empty.json")):
                key = path.name.partition(".")[0]
                if key in later and later[key] == slug:
                    continue
                if key not in expected or expected[key].podcast_slug != slug:
                    errors.append({"id": key, "error": "unrecognized output"})
    totals = sum(stats.values(), Counter())
    complete = not errors and totals["ok"] + totals["empty"] == len(expected)
    return {
        "checked_at": utc_now(),
        "complete": complete,
        "audio_checked": check_audio,
        "model": MODEL,
        "effort": EFFORT,
        "prompt": prompt,
        "totals": totals,
        "by_show": stats,
        "usage": usage,
        "errors": errors,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--check-audio", action="store_true")
    parser.add_argument("--registered", action="store_true")
    parser.add_argument("--allow-pending", action="store_true")
    args = parser.parse_args()
    result = verify(
        args.workspace,
        args.root,
        check_audio=args.check_audio,
        registered=args.registered,
    )
    print(json.dumps(result, indent=2))
    raise SystemExit(
        int(
            bool(result["errors"])
            or (not args.allow_pending and not result["complete"])
        )
    )
