"""Read explicitly marked speech on an episode page without indexing the page body."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from urllib.parse import urldefrag

from .normalize import clean_text, has_transcript_body, html_to_transcript_text
from .store import record_attempt, write_raw_artifact
from .syndicated import check_url, fetch_link

_OBJECTS = {"PodcastEpisode", "AudioObject", "VideoObject"}
_CONTAINERS = {"article", "section", "div", "details", "main"}
_BREAKS = {"p", "br", "li", "div", "section", "h2", "h3"}


def _objects(root):
    if isinstance(root, list):
        for element in root:
            yield from _objects(element)
    elif isinstance(root, dict):
        types = root.get("@type", [])
        if isinstance(types, str):
            types = [types]
        if isinstance(types, list) and any(
            t in _OBJECTS for t in types if isinstance(t, str)
        ):
            yield root
        for field in ("@graph", "associatedMedia", "audio", "video", "mainEntity"):
            if field in root:
                yield from _objects(root[field])


class TranscriptParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.live = []
        self.chunks = []
        self.blocks = []
        self.json_data = None
        self.objects = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if (
            tag == "script"
            and (attr.get("type") or "").lower() == "application/ld+json"
        ):
            self.json_data = []
        if tag in {"script", "style", "noscript", "nav", "footer", "button"}:
            self.skip += 1
            return
        if self.skip:
            return
        if tag in _CONTAINERS:
            labelled = "transcript" in (attr.get("itemprop") or "").lower().split()
            if self.live or labelled:
                self.live.append(tag)
        if self.live and tag in _BREAKS:
            self.chunks.append("\n")

    def handle_data(self, data):
        if self.json_data is not None:
            self.json_data.append(data)
        elif self.live and not self.skip:
            self.chunks.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self.json_data is not None:
            try:
                self.objects.extend(_objects(json.loads("".join(self.json_data))))
            except (ValueError, RecursionError):
                pass
            self.json_data = None
        if tag in {"script", "style", "noscript", "nav", "footer", "button"}:
            self.skip = max(0, self.skip - 1)
        elif self.live and not self.skip and self.live[-1] == tag:
            self.live.pop()
            if not self.live:
                self.blocks.append(
                    "\n".join(
                        clean_text(row)
                        for row in "".join(self.chunks).splitlines()
                        if row.strip()
                    )
                )
                self.chunks.clear()


def embedded_text(page, url, duration=None):
    parser = TranscriptParser()
    parser.feed(page)
    parser.close()
    candidates = list(parser.blocks)
    for obj in parser.objects:
        target = obj.get("url")
        if target and (
            not isinstance(target, str)
            or urldefrag(target).url.rstrip("/") != urldefrag(url).url.rstrip("/")
        ):
            continue
        value = obj.get("transcript")
        if isinstance(value, str):
            candidates.append(html_to_transcript_text(value))
    valid = {
        text.strip()
        for text in candidates
        if has_transcript_body(text)
        and len(text.split()) >= max(20, int((duration or 0) * 0.5))
    }
    # Multiple different bodies can mean related episodes are on this page.
    return next(iter(valid)) if len(valid) == 1 else None


def from_page(pipeline, conn, source, episode):
    url = episode.get("episode_url")
    if not url or url.rstrip("/") == (source.get("homepage_url") or "").rstrip("/"):
        return None
    hosts = {host.lower() for host in source.get("allowed_domains", [])}
    check_url(url, hosts)
    page = fetch_link(url, hosts, page=True)
    pipeline.check_policy(source, url, page)
    text = embedded_text(page, url, episode.get("duration_seconds"))
    if not text:
        record_attempt(
            conn,
            episode["episode_id"],
            "official_inline",
            url,
            "no_result",
            note="no unique marked episode transcript",
        )
        return None
    artifact = write_raw_artifact(
        pipeline.artifact_dir, episode, ".html", page, namespace="inline"
    )
    return {
        "content": text,
        "source_url": url,
        "source_type": "official_inline",
        "resolution_note": "Publisher transcript in structured episode markup",
        "artifact_path": str(artifact),
        "audio_path": episode.get("audio_path"),
    }
