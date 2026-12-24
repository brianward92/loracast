"""Add podcasts by name or feed URL, with their full history, in one command.

New releases are collected by the usual schedule as soon as a show is added.
Its past episodes are downloaded, transcribed and extracted in a private batch
directory, checked, then merged into the library. The command waits for usage
limits and disk space. An interrupted batch resumes on the next call.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlencode

from loracast.ingest.db import connect_readonly
from loracast.ingest.fetch import fetch_text
from loracast.ingest.registry import load_registry
from loracast.ingest.selection import _instant, _words
from loracast.paths import data_root
from ops.history_verify import captured, require

CHECKOUT = Path(__file__).resolve().parents[1]
SHORT_EPISODE = 300  # seconds; trailers and notices often hold no lesson


def say(*words):
    print(time.strftime("%H:%M"), *words, flush=True)


def find_feed(name):
    """Accept a feed URL, or a name with exactly one match in Apple's directory."""
    if name.startswith(("http://", "https://")):
        return name
    query = urlencode({"media": "podcast", "limit": 8, "term": name})
    rows = json.loads(fetch_text("https://itunes.apple.com/search?" + query))["results"]
    rows = [r for r in rows if r.get("feedUrl")]
    exact = [r for r in rows if _words(r["collectionName"]) == _words(name)]
    if len(exact) == 1:
        return exact[0]["feedUrl"]
    options = "".join(
        f"\n  {r['collectionName']} ({r.get('artistName', '')}): {r['feedUrl']}"
        for r in exact or rows
    )
    raise SystemExit(f"No single match for {name!r}. Use one of these feed URLs:{options}")


def describe(url, xml):
    try:
        channel = ET.fromstring(xml).find("channel")
    except ET.ParseError:
        channel = None
    require(channel is not None, "not a podcast feed: " + url)
    title = " ".join((channel.findtext("title") or "").split())
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
    require(slug, "the feed has no usable title: " + url)
    language = (channel.findtext("language") or "en").strip().casefold()
    require(language.startswith("en"), f"{title} is not in English ({language})")
    return {
        "slug": slug,
        "name": title,
        "adapter": "rss_html",
        "feed_url": url,
        "strategy_order": ["rss_transcript", "asr"],
        "asr_backend": "parakeet_mlx",
        "asr_model": "base.en",
        "language": "en",
    }


def block(source):
    rows = (f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in source.items())
    return "\n[[sources]]\n" + "\n".join(rows) + "\n"


def freeze(partial, found, cutoff):
    """Write the feeds and the registry that define this batch."""
    (partial / "feeds").mkdir(parents=True, mode=0o700)
    (partial / "history").mkdir(mode=0o700)
    staged = ""
    for slug, (source, xml) in found.items():
        (partial / "feeds" / f"{slug}.xml").write_text(xml, encoding="utf-8")
        seeds = captured(partial, source)
        # Anything dated after the cutoff belongs to the regular schedule.
        later = [
            s.episode_id
            for s in seeds
            if not s.published_at or _instant(s.published_at) >= _instant(cutoff)
        ]
        require(len(later) < len(seeds), f"{source['name']} has no past episodes")
        staged += block(source | ({"exclude_episode_ids": later} if later else {}))
        say(f"{source['name']}: {len(seeds) - len(later)} past episodes")
    (partial / "history/registry.toml").write_text(staged, encoding="utf-8")
    load_registry(partial / "history/registry.toml")


def enroll(root, names):
    """Start collecting new releases and freeze the feeds that define the history."""
    registry = root / "registry.toml"
    before = registry.read_bytes()
    known = load_registry(registry)["sources"]
    urls = {s["feed_url"] for s in known}
    slugs = {s["slug"].casefold() for s in known}
    cutoff = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    found = {}
    for name in names:
        url = find_feed(name)
        if url in urls:
            say("already added:", name)
            continue
        xml = fetch_text(url).lstrip(chr(65279))
        source = describe(url, xml)
        require(source["slug"] not in slugs, f"{source['name']} is already added")
        urls.add(url)
        slugs.add(source["slug"])
        found[source["slug"]] = (source, xml)
    if not found:
        return None
    partial = root / "ops" / (".add-" + time.strftime("%Y%m%d-%H%M%S"))
    following = registry.with_name("registry.next.toml")
    try:
        freeze(partial, found, cutoff)
        shutil.copy2(registry, partial / "registry.before.toml")
        additions = "".join(
            block(source | {"published_since": cutoff}) for source, _ in found.values()
        )
        following.write_bytes(before.rstrip(b"\n") + b"\n" + additions.encode())
        shutil.copymode(registry, following)
        load_registry(following)
        require(registry.read_bytes() == before, "the registry changed, try again")
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        following.unlink(missing_ok=True)
        raise
    # Make the batch resumable before the schedule sees the new shows.
    work = partial.with_name(partial.name[1:])
    partial.rename(work)
    following.replace(registry)
    return work


class Batch:
    def __init__(self, root, work, workers):
        self.root, self.work, self.workers = root, work.resolve(), workers
        self.podcasts = self.work / "history/podcasts"
        self.engine = Path(
            os.environ.get("LORACAST_PARAKEET_HOME", root / "engines/parakeet-mlx")
        )
        self.gpu = (self.engine / "env/bin/python").is_file()
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        path = [str(Path(sys.executable).parent), env.get("PATH", "")]
        if self.gpu:
            path.insert(1, str(self.engine / "env/bin"))
        self.env = env | {
            "PATH": os.pathsep.join(path),
            "PYTHONPATH": str(CHECKOUT),
            "HF_HUB_OFFLINE": "1",
            "OMP_NUM_THREADS": "2",
            "VECLIB_MAXIMUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        token = Path.home() / ".claude/oauth-token"
        if token.is_file() and token.stat().st_size:
            self.env["CLAUDE_CODE_OAUTH_TOKEN"] = token.read_text().strip()

    def preflight(self):
        for tool in ("claude", "ffmpeg"):
            require(shutil.which(tool, path=self.env["PATH"]), f"{tool} is not installed")
        require(
            self.env.get("CLAUDE_CODE_OAUTH_TOKEN"),
            "Claude login missing. Run: claude setup-token, "
            "then save the token to ~/.claude/oauth-token",
        )

    def start(self, name, *args, python=None):
        script = {"audio-download": "history_download"}.get(name, name.replace("-", "_"))
        command = [python or sys.executable, "-u", str(CHECKOUT / "ops" / f"{script}.py")]
        with (self.work / f"{name}.log").open("a") as log:
            return subprocess.Popen(
                ["nice", "-n", "8", *command, str(self.work), *map(str, args)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                env=self.env, cwd=CHECKOUT,
            )

    def download(self):
        return self.start("audio-download", "--workers", 5, "--compact")

    def recognize_gpu(self, *args, keep=0):
        if not self.gpu:
            return []
        return [
            self.start(
                "history-gpu", "--model", self.engine / "model", "--keep", keep,
                "--prefetch-workers", 2, "--gpu-workers", 3, "--decoder-batch", 96,
                *args, python=str(self.engine / "env/bin/python"),
            )
        ]

    def recognize_cpu(self, *args):
        workers = min(10, max(2, (os.cpu_count() or 4) // 3))
        return self.start("history-asr", "--workers", workers, *args)

    def extract(self, *args):
        return self.start("history-extract", "--workers", self.workers, *args)

    def last(self, name):
        path = self.work / f"{name}.log"
        lines = path.read_text(errors="replace").splitlines() if path.exists() else []
        return lines[-1] if lines else ""

    def progress(self):
        with closing(connect_readonly(self.podcasts / "state.sqlite3")) as db:
            total, ready = db.execute(
                "SELECT count(*), sum(pull_status='transcript_ready') FROM episodes"
            ).fetchone()
        done = sum(
            path.name.endswith((".jsonl", ".empty.json"))
            for path in (self.podcasts / "training_examples").glob("*/*")
        )
        note = ""
        if "quota" in self.last("history-extract"):
            note = "(waiting for the Claude usage limit)"
        elif "waiting for disk" in self.last("audio-download"):
            note = "(waiting for disk space)"
        say(f"{done} of {total} episodes done, {ready or 0} transcribed", note)

    def wait(self, *jobs):
        """Wait for workers with a progress line every five minutes."""
        shown = time.monotonic()
        while any(job.poll() is None for job in jobs):
            time.sleep(2)
            if time.monotonic() - shown >= 300:
                self.progress()
                shown = time.monotonic()
        return [job.returncode for job in jobs]

    def release_reservations(self):
        """Return recordings held by a stopped GPU worker to the shared queue."""
        with closing(connect_readonly(self.podcasts / "state.sqlite3")) as db:
            ready = {
                r[0]
                for r in db.execute(
                    "SELECT episode_id FROM episodes WHERE pull_status='transcript_ready'"
                )
            }
        for path in (self.podcasts / "audio/accelerated").glob("*/*"):
            target = self.podcasts / "audio" / path.parent.name / path.name
            if path.stem not in ready and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)

    def finish_extraction(self):
        code = self.wait(self.extract())[0]
        require(code != 4, "Claude login expired. Run: claude setup-token")
        require(code in (0, 2, 3), "extraction stopped, see history-extract.log")

    def collect(self):
        """Run every stage together, then finish the leftovers one stage at a time."""
        for name in ("pause-download", "pause-gpu", "pause-extraction"):
            (self.work / name).unlink(missing_ok=True)
        for _ in range(3):
            if self.wait(self.start("history-sources"))[0] == 0:
                break
        else:
            raise ValueError("could not read the feeds, see history-sources.log")
        running = [self.download()]
        try:
            time.sleep(5)  # the followers look at the newest line of its log
            speech = [
                *self.recognize_gpu("--follow", keep=16), self.recognize_cpu("--follow")
            ]
            running += [*speech, self.extract("--follow")]
            for _ in range(5):
                self.wait(running[0])
                if " done " in self.last("audio-download"):
                    break
                time.sleep(60)
                running[0] = self.download()
            else:
                raise ValueError("downloads keep stopping, see audio-download.log")
            self.wait(*speech)
            (self.work / "pause-extraction").touch()
            self.wait(*running)
            (self.work / "pause-extraction").unlink()
            # One more attempt at whatever is missing, GPU first and then CPU.
            for stage in (self.download, self.recognize_gpu, self.recognize_cpu):
                if stage == self.recognize_cpu:
                    self.release_reservations()
                job = stage()
                running = job if isinstance(job, list) else [job]
                self.wait(*running)
            self.finish_extraction()
        finally:
            for job in running:
                if job.poll() is None:
                    job.terminate()

    def settle_empty(self):
        """Accept trailers. Give a longer episode a second chance first."""
        aside = self.work / "retry-aside"
        results = self.podcasts / "training_examples"
        with closing(connect_readonly(self.podcasts / "state.sqlite3")) as db:
            seconds = dict(
                db.execute("SELECT episode_id, duration_seconds FROM episodes").fetchall()
            )
        retry = []
        for path in results.glob("*/*.empty.json"):
            length = seconds[path.name.partition(".")[0]]
            short = length and length <= SHORT_EPISODE
            if not short and not (aside / path.name).exists():
                retry.append(path)
        if retry:
            aside.mkdir(exist_ok=True)
            for path in retry:
                path.rename(aside / path.name)
            self.finish_extraction()
        notes = {}
        for path in results.glob("*/*.empty.json"):
            again = (aside / path.name).exists()
            notes[path.name.partition(".")[0]] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "note": "No pairs in two attempts." if again else "Short trailer or notice.",
            }
        (self.work / "empty-review.json").write_text(json.dumps(notes, indent=2) + "\n")

    def settle_missing(self):
        """Leave out what cannot be obtained, unless enough is missing to suggest a fault."""
        reasons = {}
        for name in ("downloads.jsonl", "asr-outcomes.jsonl", "extractions.jsonl"):
            path = self.work / name
            for line in path.read_text().splitlines() if path.exists() else ():
                row = json.loads(line)
                reason = row.get("reason") or row.get("error")
                if reason:
                    reasons[row["id"]] = reason
        missing, totals = {}, Counter()
        with closing(connect_readonly(self.podcasts / "state.sqlite3")) as db:
            rows = db.execute(
                "SELECT episode_id, podcast_slug, title, pull_status FROM episodes"
            ).fetchall()
        for key, slug, title, status in rows:
            totals[slug] += 1
            folder = self.podcasts / "training_examples" / slug
            written = any(
                (folder / (key + end)).exists() for end in (".jsonl", ".empty.json")
            )
            if status != "transcript_ready" or not written:
                reason = reasons.get(key, "unavailable")
                missing[key] = {"show": slug, "title": title, "reason": reason}
        for slug, count in Counter(m["show"] for m in missing.values()).items():
            require(
                count <= max(3, totals[slug] * 0.05) and count < totals[slug],
                f"{count} of {totals[slug]} {slug} episodes failed. "
                f"Run loracast add again to retry. Logs: {self.work}",
            )
        (self.work / "skipped.json").write_text(json.dumps(missing, indent=2) + "\n")
        return missing

    def applied(self):
        for path in self.work.glob("applied-*/result.json"):
            result = json.loads(path.read_text())
            if result.get("applied"):
                return result
        return None

    def merge(self):
        command = [
            sys.executable, str(CHECKOUT / "ops/history_promote.py"), str(self.work),
            "--destination", str(self.root), "--registered",
        ]
        for step in ([], ["--apply"]):
            for _ in range(120):
                result = subprocess.run(
                    command + step, capture_output=True, text=True,
                    env=self.env, cwd=CHECKOUT,
                )
                with (self.work / "merge.log").open("a") as log:
                    log.write(result.stdout + result.stderr)
                if "ingest writer is active" not in result.stderr:
                    break
                time.sleep(60)
            require(result.returncode == 0, f"merge refused, see {self.work}/merge.log")

    def run(self):
        with (self.work / "add.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                say("already running:", self.work.name)
                return
            if not self.applied():
                self.preflight()
                # A new attempt may obtain what an earlier one had to skip.
                (self.work / "skipped.json").unlink(missing_ok=True)
                self.collect()
                self.settle_empty()
                self.settle_missing()
                say("checking and saving to the library")
                self.merge()
            from loracast import catalog

            library = self.root / "podcasts"
            catalog.sync(library, library / "state.sqlite3")
            totals = self.applied()["totals"]
            (self.work / "done").touch()
            say(
                f"added {totals.get('ok', 0) + totals.get('empty', 0)} episodes "
                f"and {totals.get('pairs', 0)} Q&A pairs"
            )
            missing = json.loads((self.work / "skipped.json").read_text())
            for entry in missing.values():
                say("skipped", f"{entry['show']}: {entry['title']} ({entry['reason']})")


def unfinished(root):
    return [
        path
        for path in sorted((root / "ops").glob("add-*"))
        if path.is_dir() and not (path / "done").exists()
    ]


def main(names, *, workers=32):
    os.umask(0o077)
    root = data_root().resolve()
    (root / "ops").mkdir(exist_ok=True)
    try:
        require(workers >= 1, "expected at least one worker")
        if names:
            enroll(root, names)
        batches = unfinished(root)
        if not batches:
            say("nothing to do")
        for work in batches:
            Batch(root, work, workers).run()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return 0
