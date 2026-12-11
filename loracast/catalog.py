"""Catalog of every extraction on disk, by episode and model configuration.

Extraction outputs stay as JSONL files; the catalog is a SQLite index rebuilt
from them, so it can never disagree with the files. Three trees are indexed
under the podcasts directory:

* ``training_examples/<podcast>/<episode>.jsonl``: production, one extraction
  per episode. This is what ``loracast train`` reads.
* ``extraction_versions/<label>/.../<podcast>/<episode>.jsonl``: side-by-side
  extractions kept for comparison (role ``version``).
* ``archive/<label>/<podcast>/<episode>.jsonl``: production extractions that a
  backfill replaced (role ``archive``), kept until purged.

``<episode>.empty.json`` markers are indexed as extractions with zero pairs.

A configuration is (model, context, backend, effort, prompt hash). Rows written
before a field was recorded carry an empty string for it.

The backfill replaces production extractions made by one model with fresh ones
from the current configuration, a (podcast, year) cell at a time: it finishes
the podcast with the fewest remaining episodes first, newest year first, so
whole podcasts clear early and their archived files can be purged together.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .extract.backends import ExtractorBackend
from .extract.run import default_run_id, extract_one, load_spec, utc_now

SCHEMA = """
CREATE TABLE episodes (
    episode_id TEXT PRIMARY KEY,
    podcast_slug TEXT NOT NULL,
    seq INTEGER NOT NULL,          -- 1-based publish order within the podcast
    title TEXT NOT NULL,
    published_at TEXT,
    year INTEGER,
    duration_seconds INTEGER,
    transcript_ready INTEGER NOT NULL
);
CREATE TABLE configs (
    config_id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    context TEXT NOT NULL,
    backend TEXT NOT NULL,
    effort TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    label TEXT NOT NULL,
    UNIQUE (model, context, backend, effort, prompt_sha256)
);
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT,
    ended_at TEXT,
    recorded INTEGER NOT NULL      -- 0: inferred from file times, per day
);
CREATE TABLE extractions (
    extraction_id INTEGER PRIMARY KEY,
    episode_id TEXT NOT NULL,
    podcast_slug TEXT NOT NULL,
    config_id INTEGER NOT NULL REFERENCES configs,
    run_id TEXT NOT NULL REFERENCES runs,
    role TEXT NOT NULL,            -- prod, version, archive
    status TEXT NOT NULL,          -- ok, empty
    pair_count INTEGER NOT NULL,
    started_at TEXT,
    written_at TEXT,
    path TEXT NOT NULL UNIQUE
);
CREATE INDEX idx_extractions_episode ON extractions (episode_id);
CREATE INDEX idx_extractions_config ON extractions (config_id, role);
CREATE TABLE pairs (
    extraction_id INTEGER NOT NULL REFERENCES extractions,
    idx INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    PRIMARY KEY (extraction_id, idx)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

ROLES = {
    "training_examples": "prod",
    "extraction_versions": "version",
    "archive": "archive",
    "staging": "staging",
}


def catalog_path(podcasts: Path) -> Path:
    return podcasts / "catalog.sqlite3"


def split_model(model: str | None) -> tuple[str, str]:
    """``claude-opus-4-8[1m]`` -> (``claude-opus-4-8``, ``1m``)."""
    model = model or ""
    if model.endswith("]") and "[" in model:
        base, _, ctx = model[:-1].partition("[")
        return base, ctx
    return model, ""


def window_label(tokens: int | None) -> str:
    if not tokens:
        return ""
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}m"
    return f"{tokens // 1000}k"


def config_key(source: dict) -> tuple[str, str, str, str, str]:
    model, context = split_model(source.get("model"))
    context = context or window_label(source.get("context_window"))
    return (
        model,
        context,
        source.get("backend") or "",
        source.get("effort") or "",
        source.get("prompt_sha256") or "",
    )


def config_label(key: tuple[str, str, str, str, str]) -> str:
    model, context, _backend, effort, prompt = key
    parts = [model or "?"]
    if context:
        parts[0] += f"[{context}]"
    parts.append(effort or "?")
    parts.append(prompt[:8] if prompt else "?")
    return "/".join(parts)


def _mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _read_extraction(path: Path) -> tuple[dict, list[tuple[str, str]], str]:
    """Return (source, [(question, answer)], status) for one file."""
    if path.name.endswith(".empty.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        return record, [], "empty"
    source: dict = {}
    pairs: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = source or row.get("source") or {}
            messages = row["messages"]
            pairs.append((messages[0]["content"], messages[1]["content"]))
    return source, pairs, "ok"


def _iter_files(podcasts: Path):
    for top, role in ROLES.items():
        root = podcasts / top
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if any(part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if path.name.endswith(".jsonl") or path.name.endswith(".empty.json"):
                yield role, path


def sync(podcasts: Path, state_db: Path) -> dict:
    """Rebuild the catalog from the files and the ingest database."""
    target = catalog_path(podcasts)
    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    previous_meta: dict[str, str] = {}
    if target.exists():
        with sqlite3.connect(target) as old:
            try:
                previous_meta = dict(old.execute("SELECT key, value FROM meta"))
            except sqlite3.Error:
                previous_meta = {}

    conn = sqlite3.connect(tmp)
    conn.executescript(SCHEMA)
    state = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    episodes = list(
        state.execute(
            "SELECT episode_id, podcast_slug, title, published_at, duration_seconds, "
            "pull_status = 'transcript_ready' AND transcript_path IS NOT NULL AS ready "
            "FROM episodes ORDER BY podcast_slug, published_at, episode_id"
        )
    )
    state.close()
    seq: dict[str, int] = {}
    for row in episodes:
        seq[row["podcast_slug"]] = seq.get(row["podcast_slug"], 0) + 1
        published = row["published_at"]
        conn.execute(
            "INSERT INTO episodes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row["episode_id"],
                row["podcast_slug"],
                seq[row["podcast_slug"]],
                row["title"],
                published,
                int(published[:4]) if published and published[:4].isdigit() else None,
                row["duration_seconds"],
                int(bool(row["ready"])),
            ),
        )
    known = {row["episode_id"] for row in episodes}

    configs: dict[tuple, int] = {}
    runs: dict[str, list] = {}
    stats = {"files": 0, "pairs": 0, "unknown_episodes": 0, "unreadable": []}
    for role, path in _iter_files(podcasts):
        try:
            source, pairs, status = _read_extraction(path)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            stats["unreadable"].append(f"{path}: {exc}")
            continue
        episode_id = path.name.split(".")[0]
        podcast = path.parent.name
        if episode_id not in known:
            stats["unknown_episodes"] += 1
        key = config_key(source)
        if key not in configs:
            cur = conn.execute(
                "INSERT INTO configs (model, context, backend, effort, prompt_sha256, label) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (*key, config_label(key)),
            )
            configs[key] = cur.lastrowid
        written = source.get("written_at") or _mtime(path)
        started = source.get("started_at")
        run_id = source.get("run_id")
        recorded = 1
        if not run_id:
            run_id = f"inferred:{role}:{config_label(key)}:{written[:10]}"
            recorded = 0
        span = runs.setdefault(run_id, [started or written, written, recorded])
        span[0] = min(span[0], started or written)
        span[1] = max(span[1], written)
        cur = conn.execute(
            "INSERT INTO extractions (episode_id, podcast_slug, config_id, run_id, role, "
            "status, pair_count, started_at, written_at, path) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                episode_id,
                podcast,
                configs[key],
                run_id,
                role,
                status,
                len(pairs),
                started,
                written,
                str(path.relative_to(podcasts)),
            ),
        )
        conn.executemany(
            "INSERT INTO pairs VALUES (?, ?, ?, ?)",
            [(cur.lastrowid, i, q, a) for i, (q, a) in enumerate(pairs)],
        )
        stats["files"] += 1
        stats["pairs"] += len(pairs)
    conn.executemany(
        "INSERT INTO runs VALUES (?, ?, ?, ?)",
        [(run_id, s, e, r) for run_id, (s, e, r) in runs.items()],
    )
    previous_meta["synced_at"] = utc_now()
    conn.executemany("INSERT INTO meta VALUES (?, ?)", previous_meta.items())
    conn.commit()
    conn.close()
    os.replace(tmp, target)
    stats["catalog"] = str(target)
    return stats


def _connect(podcasts: Path) -> sqlite3.Connection:
    path = catalog_path(podcasts)
    if not path.exists():
        raise SystemExit(f"no catalog at {path}; run `loracast catalog sync` first")
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def target_key(model: str, backend: str, effort: str | None) -> tuple:
    base, context = split_model(model)
    prompt = hashlib.sha256(load_spec().encode("utf-8")).hexdigest()
    return (base, context, backend, effort or "", prompt)


def backlog_cells(conn: sqlite3.Connection, replace_model: str) -> list[sqlite3.Row]:
    """Remaining production episodes by ``replace_model``, per (podcast, year)."""
    return list(
        conn.execute(
            "SELECT x.podcast_slug, e.year, COUNT(*) AS remaining "
            "FROM extractions x JOIN configs c USING (config_id) "
            "JOIN episodes e USING (episode_id) "
            "WHERE x.role = 'prod' AND c.model = ? "
            "GROUP BY x.podcast_slug, e.year ORDER BY x.podcast_slug, e.year DESC",
            (split_model(replace_model)[0],),
        )
    )


def _date_filter(since: str | None, until: str | None) -> tuple[str, list[str]]:
    sql, params = "", []
    if since:
        sql += " AND e.published_at >= ?"
        params.append(since)
    if until:
        sql += " AND e.published_at < ?"
        params.append(until)
    return sql, params


def pick_backfill(
    conn: sqlite3.Connection,
    replace_model: str,
    limit: int,
    skip: set[str],
    since: str | None = None,
    until: str | None = None,
) -> list[sqlite3.Row]:
    """Next ``limit`` episodes: smallest podcast backlog first, newest year first."""
    rows = list(
        conn.execute(
            "WITH backlog AS ("
            "  SELECT x.podcast_slug, e.episode_id, e.year, e.published_at "
            "  FROM extractions x JOIN configs c USING (config_id) "
            "  JOIN episodes e USING (episode_id) "
            "  WHERE x.role = 'prod' AND c.model = ? AND e.transcript_ready = 1"
            + _date_filter(since, until)[0]
            + ") "
            "SELECT b.*, (SELECT COUNT(*) FROM backlog o "
            "             WHERE o.podcast_slug = b.podcast_slug) AS podcast_remaining "
            "FROM backlog b "
            "ORDER BY podcast_remaining, b.podcast_slug, b.year DESC, b.published_at DESC",
            (split_model(replace_model)[0], *_date_filter(since, until)[1]),
        )
    )
    return [row for row in rows if row["episode_id"] not in skip][:limit]


def pick_recent(
    conn: sqlite3.Connection,
    target: tuple,
    limit: int,
    skip: set[str],
    since: str | None = None,
    until: str | None = None,
) -> list[sqlite3.Row]:
    """Next ``limit`` episodes that are not good, newest first."""
    date_sql, date_params = _date_filter(since, until)
    rows = conn.execute(
        "SELECT e.episode_id, e.podcast_slug, e.year FROM episodes e "
        f"WHERE e.transcript_ready = 1 AND NOT {GOOD_SQL}{date_sql} "
        "ORDER BY e.published_at DESC, e.episode_id",
        (*good_params(target), *date_params),
    )
    out = []
    for row in rows:
        if row["episode_id"] in skip:
            continue
        out.append(row)
        if len(out) >= limit:
            break
    return out


def backfill(
    backend: ExtractorBackend,
    podcasts: Path,
    state_db: Path,
    replace_model: str | None,
    limit: int,
    parallel: int,
    timeout_s: int,
    run_id: str | None = None,
    order: str = "recent",
    since: str | None = None,
    until: str | None = None,
    replace_on_empty: bool = False,
) -> dict:
    """Re-extract ``limit`` production episodes made by ``replace_model``.

    The new extraction is written to ``staging/`` first. Only when it has
    pairs does the old production file move to ``archive/<model>/`` and the
    new one take its place; an empty reply leaves production untouched and
    parks the episode (its staging marker) so later runs move on. With
    ``replace_on_empty`` an empty reply replaces production instead: the old
    file is archived and the new empty marker takes its place, and parked
    episodes are picked again.
    """
    sync(podcasts, state_db)
    conn = _connect(podcasts)
    staging = podcasts / "staging"
    parked = {p.name.split(".")[0] for p in staging.glob("*/*.empty.json")}
    if replace_on_empty:
        parked = set()
    if order == "recent":
        target = target_key(backend.model, backend.name, getattr(backend, "effort", None))
        picked = pick_recent(conn, target, limit, parked, since, until)
    else:
        if not replace_model:
            raise ValueError("podcast order needs replace_model")
        picked = pick_backfill(conn, replace_model, limit, parked, since, until)
    old_models = {
        row["episode_id"]: row["model"] or "unknown"
        for row in conn.execute(
            "SELECT x.episode_id, c.model FROM extractions x JOIN configs c USING (config_id) "
            "WHERE x.role = 'prod'"
        )
    }
    conn.close()
    run_id = run_id or default_run_id("backfill")
    state = sqlite3.connect(f"file:{state_db}?mode=ro", uri=True)
    state.row_factory = sqlite3.Row
    jobs = []
    for row in picked:
        meta = state.execute(
            "SELECT title, published_at, transcript_path FROM episodes WHERE episode_id = ?",
            (row["episode_id"],),
        ).fetchone()
        slug, episode_id = row["podcast_slug"], row["episode_id"]
        jobs.append(
            {
                "episode_id": episode_id,
                "podcast_slug": slug,
                "title": meta["title"],
                "published_at": meta["published_at"],
                "transcript_path": meta["transcript_path"],
                "output_path": str(staging / slug / f"{episode_id}.jsonl"),
                "empty_marker": str(staging / slug / f"{episode_id}.empty.json"),
            }
        )
    state.close()
    stats = {"episodes": len(jobs), "replaced": 0, "empty": 0, "failed": 0, "pairs": 0,
             "errors": [], "cells": sorted({f"{r['podcast_slug']}/{r['year']}" for r in picked})}
    if not jobs:
        print("backfill: nothing left to replace", file=sys.stderr)
        return stats
    spec = load_spec()
    with cf.ThreadPoolExecutor(max_workers=parallel) as pool:
        futures = {
            pool.submit(extract_one, backend, spec, job, timeout_s, run_id): job
            for job in jobs
        }
        for future in cf.as_completed(futures):
            job = futures[future]
            label_ep = f"{job['podcast_slug']}/{job['episode_id']}"
            try:
                _, count = future.result()
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                stats["errors"].append({"episode": label_ep, "error": str(exc)})
                print(f"  [FAIL] {label_ep}: {exc}", file=sys.stderr)
                continue
            prod = podcasts / "training_examples" / job["podcast_slug"] / f"{job['episode_id']}.jsonl"
            label = old_models.get(job["episode_id"], "unknown")
            archived = podcasts / "archive" / label / job["podcast_slug"] / prod.name
            if count == 0:
                stats["empty"] += 1
                if prod.exists() and not replace_on_empty:
                    print(f"  [EMPTY] {label_ep}: parked in staging", file=sys.stderr)
                    continue
                if prod.exists():
                    archived.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(prod, archived)
                # Production held no pairs either: the new marker replaces the old.
                marker = prod.with_name(f"{job['episode_id']}.empty.json")
                archived.parent.mkdir(parents=True, exist_ok=True)
                if marker.exists():
                    os.replace(marker, archived.with_name(marker.name))
                prod.parent.mkdir(parents=True, exist_ok=True)
                os.replace(job["empty_marker"], marker)
                print(f"  [EMPTY] {label_ep}: empty again; marker replaced", file=sys.stderr)
                continue
            archived.parent.mkdir(parents=True, exist_ok=True)
            if prod.exists():
                os.replace(prod, archived)
            old_marker = prod.with_name(f"{job['episode_id']}.empty.json")
            if old_marker.exists():
                os.replace(old_marker, archived.with_name(old_marker.name))
            prod.parent.mkdir(parents=True, exist_ok=True)
            os.replace(job["output_path"], prod)
            stats["replaced"] += 1
            stats["pairs"] += count
            print(f"  [OK  ] {label_ep}: {count} pairs, old file archived", file=sys.stderr)
    sync(podcasts, state_db)
    return stats


def purge_archive(podcasts: Path, model: str, podcast: str) -> dict:
    """Delete ``archive/<model>/<podcast>`` once no production file uses ``model``."""
    conn = _connect(podcasts)
    remaining = conn.execute(
        "SELECT COUNT(*) FROM extractions x JOIN configs c USING (config_id) "
        "WHERE x.role = 'prod' AND c.model = ? AND x.podcast_slug = ?",
        (split_model(model)[0], podcast),
    ).fetchone()[0]
    conn.close()
    if remaining:
        raise SystemExit(
            f"{podcast} still has {remaining} production episode(s) from {model}; "
            "finish the backfill first"
        )
    target = podcasts / "archive" / split_model(model)[0] / podcast
    if not target.exists():
        return {"deleted": 0, "path": str(target)}
    count = sum(1 for _ in target.glob("*.jsonl"))
    shutil.rmtree(target)
    return {"deleted": count, "path": str(target)}


GOOD_SQL = (
    "EXISTS (SELECT 1 FROM extractions g JOIN configs gc USING (config_id) "
    "WHERE g.episode_id = e.episode_id AND gc.model = ? AND gc.effort = ? "
    "AND gc.prompt_sha256 = ? AND (g.role = 'prod' OR "
    "(g.role = 'staging' AND g.status = 'empty')))"
)


def good_params(target: tuple) -> tuple[str, str, str]:
    """A target key reduced to what makes an extraction good: model, effort, prompt."""
    return (target[0], target[3], target[4])


def clean_from(conn: sqlite3.Connection, target: tuple) -> str | None:
    """Earliest publish date from which every ready episode is good.

    Good means extracted by the target model at the target effort with the
    current prompt: in production, or tried and parked empty in staging while
    production keeps an older extraction.
    """
    rows = conn.execute(
        f"SELECT e.published_at, {GOOD_SQL} AS good FROM episodes e "
        "WHERE e.transcript_ready = 1 ORDER BY e.published_at DESC",
        good_params(target),
    )
    earliest = None
    for row in rows:
        if not row[1]:
            break
        earliest = row[0]
    return earliest[:10] if earliest else None


def _table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join("" if v is None else str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def completion_rows(
    conn: sqlite3.Connection, target: tuple, compare_models: list[str], months: int
) -> list[list]:
    """Per (podcast, month): episodes, good, and each compare model's count."""
    model, _ctx, _backend, effort, prompt = target
    cols = [f"SUM({GOOD_SQL})"]
    params: list = list(good_params(target))
    for other in compare_models:
        cols.append(
            "SUM(EXISTS (SELECT 1 FROM extractions v JOIN configs vc USING (config_id) "
            "WHERE v.episode_id = e.episode_id AND vc.model = ? AND vc.effort = ? "
            "AND vc.prompt_sha256 = ?))"
        )
        params += [split_model(other)[0], effort, prompt]
    since = conn.execute(
        "SELECT substr(date(MAX(published_at), 'start of month', ?), 1, 7) FROM episodes",
        (f"-{max(months, 1) - 1} months",),
    ).fetchone()[0] or ""
    rows = conn.execute(
        "SELECT e.podcast_slug, substr(e.published_at, 1, 7) AS month, COUNT(*), "
        + ", ".join(cols)
        + " FROM episodes e WHERE e.transcript_ready = 1 AND substr(e.published_at, 1, 7) >= ? "
        "GROUP BY 1, 2 ORDER BY 1, 2 DESC",
        (*params, since),
    ).fetchall()
    return [list(r) for r in rows]


def report(
    podcasts: Path,
    target: tuple,
    replace_model: str | None,
    out_dir: Path | None,
    compare_models: list[str] | None = None,
    months: int = 12,
) -> str:
    conn = _connect(podcasts)
    synced = conn.execute("SELECT value FROM meta WHERE key = 'synced_at'").fetchone()
    target_row = conn.execute(
        "SELECT config_id, label FROM configs WHERE model = ? AND context = ? "
        "AND backend = ? AND effort = ? AND prompt_sha256 = ?",
        target,
    ).fetchone()
    target_id = target_row["config_id"] if target_row else None
    out = [f"# LoRACast catalog report", "", f"Catalog synced {synced[0] if synced else '?'}. "
           f"Target configuration: `{config_label(target)}`.", ""]

    totals = conn.execute(
        "SELECT (SELECT COUNT(*) FROM episodes) AS episodes, "
        "(SELECT COUNT(*) FROM episodes WHERE transcript_ready = 1) AS ready, "
        "(SELECT COUNT(DISTINCT episode_id) FROM extractions WHERE role = 'prod') AS covered, "
        "(SELECT COUNT(*) FROM episodes e WHERE transcript_ready = 1 AND NOT EXISTS "
        " (SELECT 1 FROM extractions x WHERE x.episode_id = e.episode_id AND x.role = 'prod')) AS missing, "
        "(SELECT COUNT(*) FROM (SELECT episode_id FROM extractions WHERE role = 'prod' "
        " GROUP BY episode_id HAVING COUNT(*) > 1)) AS doubled"
    ).fetchone()
    out += ["## Coverage", "",
            f"{totals['episodes']} episodes, {totals['ready']} with transcripts. "
            f"{totals['covered']} have a production extraction; {totals['missing']} ready "
            f"episodes have none. Episodes with more than one production file: {totals['doubled']}.",
            ""]
    since = clean_from(conn, target)
    good = conn.execute(
        f"SELECT COUNT(*) FROM episodes e WHERE transcript_ready = 1 AND {GOOD_SQL}",
        good_params(target),
    ).fetchone()[0]
    out += [f"Production is in the target configuration for every episode published "
            f"from **{since or 'no date yet'}** onward. Good episodes overall: {good} of "
            f"{totals['ready']}.", ""]

    rows = conn.execute(
        "SELECT c.label, x.role, COUNT(*) AS files, SUM(x.status = 'ok') AS ok, "
        "SUM(x.status = 'empty') AS empty, SUM(x.pair_count) AS pairs, "
        "MIN(x.written_at) AS first, MAX(x.written_at) AS last "
        "FROM extractions x JOIN configs c USING (config_id) "
        "GROUP BY c.config_id, x.role ORDER BY x.role, pairs DESC"
    ).fetchall()
    out += ["## Extractions by configuration", "",
            "Label is model[context]/effort/prompt hash; `?` was not recorded.", "",
            _table(["Configuration", "Role", "Files", "OK", "Empty", "Pairs", "First", "Last"],
                   [[r["label"], r["role"], r["files"], r["ok"], r["empty"], r["pairs"],
                     (r["first"] or "")[:10], (r["last"] or "")[:10]] for r in rows]), ""]

    configs = [r["label"] for r in conn.execute(
        "SELECT DISTINCT c.label FROM extractions x JOIN configs c USING (config_id) "
        "WHERE x.role = 'prod' ORDER BY c.label")]
    grid = []
    for podcast in [r[0] for r in conn.execute("SELECT DISTINCT podcast_slug FROM episodes ORDER BY 1")]:
        counts = dict(conn.execute(
            "SELECT c.label, COUNT(*) FROM extractions x JOIN configs c USING (config_id) "
            "WHERE x.role = 'prod' AND x.podcast_slug = ? GROUP BY c.label", (podcast,)))
        grid.append([podcast] + [counts.get(label, 0) for label in configs])
    out += ["## Production episodes by podcast and configuration", "",
            _table(["Podcast"] + configs, grid), ""]

    overlap = conn.execute(
        "SELECT COUNT(*) FROM (SELECT episode_id FROM extractions "
        "GROUP BY episode_id HAVING COUNT(DISTINCT config_id) > 1)").fetchone()[0]
    out += [f"Episodes extracted under more than one configuration (any role): {overlap}.", ""]

    if replace_model:
        cells = backlog_cells(conn, replace_model)
        total = sum(r["remaining"] for r in cells)
        archived = dict(conn.execute(
            "SELECT x.podcast_slug, COUNT(*) FROM extractions x JOIN configs c USING (config_id) "
            "WHERE x.role = 'archive' AND c.model = ? GROUP BY 1", (split_model(replace_model)[0],)))
        out += [f"## Backfill: replacing `{replace_model}`", "",
                f"{total} production episodes remain."]
        if cells:
            out += ["", _table(["Podcast", "Year", "Remaining"],
                               [[r["podcast_slug"], r["year"], r["remaining"]] for r in cells])]
        pending = {r["podcast_slug"] for r in cells}
        ready = sorted(p for p in archived if p not in pending)
        out += ["", "Archived files ready to purge (podcast fully replaced): "
                + (", ".join(f"{p} ({archived[p]})" for p in ready) if ready else "none") + ".", ""]
        parked = sorted(str(p.relative_to(podcasts)) for p in (podcasts / "staging").glob("*/*.empty.json"))
        out += [f"Backfill episodes parked after an empty reply: {len(parked)}.", ""]

    compare_models = compare_models or []
    comp = completion_rows(conn, target, compare_models, months)
    headers = ["Podcast", "Month", "Episodes", f"{target[0]} {target[3]}"] + [
        f"{m} {target[3]}" for m in compare_models
    ]
    out += [f"## Completion by podcast and month (last {months} months)", "",
            "Counts episodes extracted with the current prompt at the target effort.", "",
            _table(headers, comp), ""]

    recent = conn.execute(
        "SELECT r.run_id, r.started_at, r.ended_at, COUNT(*) AS files, SUM(x.pair_count) AS pairs "
        "FROM runs r JOIN extractions x USING (run_id) WHERE r.recorded = 1 "
        "GROUP BY r.run_id ORDER BY r.ended_at DESC LIMIT 10").fetchall()
    out += ["## Recent recorded runs", "",
            _table(["Run", "Started", "Ended", "Files", "Pairs"],
                   [[r["run_id"], r["started_at"], r["ended_at"], r["files"], r["pairs"]] for r in recent])
            if recent else "None recorded yet.", ""]
    conn.close()
    text = "\n".join(out)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d", time.gmtime())
        (out_dir / f"catalog-{stamp}.md").write_text(text, encoding="utf-8")
        (out_dir / "latest.md").write_text(text, encoding="utf-8")
    return text
