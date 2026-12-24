"""Freeze related episode groups for splits without sharing answers across splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from ..ingest.db import connect_readonly
from ..paths import data_root
from .build_dataset import load_jsonl


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def passages(text):
    """Sample ten-word excerpts at stable word boundaries, regardless of intro length."""
    words = re.findall(r"\w+", re.sub(r"(?im)^speaker \d+:\s*", "", text.casefold()))
    result = set()
    for i, word in enumerate(words):
        if i + 10 > len(words):
            break
        if len(word) < 4 or zlib.crc32(word.encode()) % 16:
            continue
        excerpt = " ".join(words[i : i + 10]).encode()
        result.add(hashlib.blake2b(excerpt, digest_size=8).digest())
    return result


def groups(podcasts: Path):
    """Use one stable representative for related episodes in a fixed snapshot."""
    parent = {}
    index = defaultdict(list)
    sizes = {}
    exact = {}
    links = Counter()

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(key, other, why):
        left, right = find(key), find(other)
        if left != right:
            parent[max(left, right)] = min(left, right)
            links[why] += 1

    with closing(connect_readonly(podcasts / "state.sqlite3")) as db:
        rows = db.execute(
            "SELECT episode_id, podcast_slug, transcript_path FROM episodes "
            "WHERE pull_status='transcript_ready' ORDER BY podcast_slug,episode_id"
        )
        for episode_id, slug, path in rows:
            key = f"podcast:{slug}:{episode_id}"
            parent[key] = key
            content = Path(path).read_text(encoding="utf-8")
            transcript = hashlib.sha256(content.encode()).digest()
            union(key, exact.setdefault(("transcript", transcript), key), "same_text")
            for row in load_jsonl(
                podcasts / "training_examples" / slug / (episode_id + ".jsonl")
            ):
                question = normalized(row["messages"][0]["content"])
                if question:
                    union(
                        key,
                        exact.setdefault(("question", question), key),
                        "same_question",
                    )

            # Many shared passages over both recordings indicate repeated material.
            # A single advert or a recurring introduction should have little effect.
            samples = passages(content)
            sizes[key] = len(samples)
            overlap = Counter()
            for token in samples:
                matches = index[token]
                if len(matches) < 40:
                    overlap.update(matches)
                    matches.append(key)
            for other, shared in overlap.items():
                shorter, longer = sorted((len(samples), sizes[other]))
                if shared >= max(32, 0.40 * shorter, 0.25 * longer):
                    union(key, other, "repeated_passages")

    members = {key: find(key) for key in parent}
    return {
        "version": 1,
        "episodes": members,
        "groups": len(set(members.values())),
        "links": dict(links),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = groups(data_root() / "podcasts")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as dest:
        dest.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        len(result["episodes"]),
        "episodes in",
        result["groups"],
        "groups",
        result["links"],
    )


if __name__ == "__main__":
    main()
