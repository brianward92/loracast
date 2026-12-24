"""Optional publication and editorial boundaries for RSS discovery."""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import UTC, datetime
from urllib.parse import urlsplit

from .adapters import EpisodeSeed


def _words(text: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", html.unescape(text))
    return " ".join(re.findall(r"[^\W_]+", plain.casefold()))


def _instant(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("use a quoted ISO timestamp with a UTC offset")
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None:
        raise ValueError("publication timestamp requires a UTC offset")
    return instant.astimezone(UTC)


def validate_selection(source: dict, slugs: set[str]) -> None:
    if "published_since" in source:
        _instant(source["published_since"])
    for key in (
        "exclude_title_prefixes",
        "exclude_description_prefixes",
        "exclude_episode_ids",
        "exclude_duplicates_from",
    ):
        values = source.get(key, [])
        if not isinstance(values, list) or not all(
            isinstance(v, str) and _words(v) for v in values
        ):
            raise ValueError(f"{key} must be a list of nonempty strings")
    if not all(
        re.fullmatch("[0-9a-f]{16}", v) for v in source.get("exclude_episode_ids", [])
    ):
        raise ValueError("invalid excluded episode ID")
    peers = set(source.get("exclude_duplicates_from", []))
    if source["slug"] in peers or not peers <= slugs:
        raise ValueError("duplicate comparison requires other registered feeds")


def _keys(seed: EpisodeSeed):
    """Compare raw entries across feeds, independent of fetch order or date cutoffs."""
    yield ("id", seed.episode_id)
    if seed.audio_url:
        url = urlsplit(seed.audio_url)
        if url.netloc and url.path and url.path != "/":
            yield ("audio", url.netloc.lower(), url.path)
    # Publishers often add the name of the originating show to a repost.
    title = _words(seed.title)
    if len(title) >= 24 and len(title.split()) >= 4:
        yield ("title", title)
    for separator in re.finditer(r"[|:]|\s+[–—-]\s+", seed.title):
        for part in (seed.title[: separator.start()], seed.title[separator.end() :]):
            section = _words(part)
            if section != title and len(section) >= 32 and len(section.split()) >= 6:
                yield ("title", section)
    # A changed headline can still have the same long, distinctive introduction.
    words = _words(seed.description).split()
    if len(words) >= 30 and len(set(words[:30])) >= 18:
        yield ("description", tuple(words[:30]))


def select_episodes(
    source: dict,
    seeds: list[EpisodeSeed],
    load_feed: Callable[[str], list[EpisodeSeed]],
    *,
    now: datetime | None = None,
) -> list[EpisodeSeed]:
    """Filter before applying any limit or writing rows. Existing rows are untouched."""
    if "published_since" in source:
        start = _instant(source["published_since"])
        end = now or datetime.now(UTC)
        seeds = [
            seed
            for seed in seeds
            if seed.published_at and start <= _instant(seed.published_at) <= end
        ]
    ids = set(source.get("exclude_episode_ids", []))
    if ids:
        seeds = [seed for seed in seeds if seed.episode_id not in ids]
    for field in ("title", "description"):
        prefixes = tuple(
            _words(text) + " " for text in source.get(f"exclude_{field}_prefixes", [])
        )
        if prefixes:
            seeds = [
                seed
                for seed in seeds
                if not (_words(getattr(seed, field)) + " ").startswith(prefixes)
            ]
    if seeds and source.get("exclude_duplicates_from"):
        keys = set()
        for slug in source["exclude_duplicates_from"]:
            peers = load_feed(slug)
            if not peers:
                raise ValueError("empty comparison feed, deferring discovery")
            for peer in peers:
                keys.update(_keys(peer))
        seeds = [seed for seed in seeds if keys.isdisjoint(_keys(seed))]
    return seeds
