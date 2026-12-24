"""Load the podcast source registry from TOML."""

from __future__ import annotations

import re
import tomllib
from importlib.resources import files
from pathlib import Path

from ..paths import data_root
from .selection import validate_selection

_REQUIRED_KEYS = ("slug", "name", "adapter", "feed_url")


def default_registry_text() -> str:
    """Return the text of the example registry shipped inside the package."""
    return (files("loracast.ingest") / "registry_default.toml").read_text(
        encoding="utf-8"
    )


def study_slugs() -> tuple[str, ...]:
    """Always resolve the study list from package data, independent of local settings."""
    return tuple(
        row["slug"] for row in tomllib.loads(default_registry_text())["sources"]
    )


def user_registry_path() -> Path:
    """Return the per-user registry location: ``$LORACAST_DATA/registry.toml``."""
    return data_root() / "registry.toml"


def _validate(sources: list) -> None:
    seen = set()
    methods = {
        "official_site",
        "official_inline",
        "official_youtube",
        "apple_podcasts",
        "rss_transcript",
        "asr",
    }
    for source in sources:
        for key in _REQUIRED_KEYS:
            if key not in source:
                raise ValueError(f"registry source missing required key: {key}")
        slug = source["slug"]
        if not isinstance(slug, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]*", slug
        ):
            raise ValueError("invalid registry slug")
        if slug.casefold() in seen:
            raise ValueError("duplicate registry slug")
        seen.add(slug.casefold())
        if source.get("asr_backend", "faster_whisper") not in (
            "faster_whisper",
            "parakeet_mlx",
        ):
            raise ValueError("invalid asr_backend")
        order = source.get("strategy_order", [])
        if not isinstance(order, list) or not all(
            isinstance(s, str) and s in methods for s in order
        ):
            raise ValueError("invalid strategy_order")
        if len(set(order)) != len(order):
            raise ValueError("duplicate strategy")
        for key in ("allowed_domains", "transcript_domains"):
            domains = source.get(key, [])
            if not isinstance(domains, list) or not all(
                isinstance(h, str) and re.fullmatch(r"[a-zA-Z0-9.-]+", h)
                for h in domains
            ):
                raise ValueError(f"{key} must be a list of hostnames")
        if "official_inline" in order and not source.get("allowed_domains"):
            raise ValueError("official_inline requires allowed_domains")
    slugs = {source["slug"] for source in sources}
    for source in sources:
        validate_selection(source, slugs)


def load_registry(path: Path | str | None = None) -> dict:
    """Read a registry TOML file into the config shape the pipeline expects:
    ``{"sources": [{slug, name, adapter, feed_url, ...}, ...]}``.

    With no ``path``, use ``$LORACAST_DATA/registry.toml`` when it exists and
    otherwise fall back to the example registry packaged with loracast.
    """
    if path is not None:
        registry_path = Path(path).expanduser()
        if not registry_path.exists():
            raise FileNotFoundError(
                f"registry file not found: {registry_path}\n"
                "Pass an existing file with --registry, or run "
                "'loracast ingest init-registry' to write an editable copy of "
                "the built-in registry to $LORACAST_DATA/registry.toml."
            )
        text = registry_path.read_text(encoding="utf-8")
    else:
        user_path = user_registry_path()
        text = (
            user_path.read_text(encoding="utf-8")
            if user_path.is_file()
            else default_registry_text()
        )

    data = tomllib.loads(text)
    sources = data.get("sources", [])
    _validate(sources)
    return {"sources": sources}
