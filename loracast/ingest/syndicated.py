"""Episode-specific transcripts linked by a feed. No network calls during discovery."""

from __future__ import annotations

import html
import json
import math
import re
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .fetch import USER_AGENT
from .store import record_attempt, write_raw_artifact

PREFIXES = (
    "{https://podcastindex.org/namespace/1.0}",
    "{https://podcastindex.org/namespace/1.0/}",
    "{http://podcastindex.org/namespace/1.0}",
)
FORMATS = {
    "application/srt": "srt",
    "application/x-subrip": "srt",
    "text/srt": "srt",
    "text/vtt": "vtt",
    "application/json": "json",
    "text/plain": "txt",
}
MAX_BYTES = 8 * 1024 * 1024
STAMP = re.compile(r"^(?:(\d+):)?(\d{1,2}):(\d{2})(?:[.,]\d+)?$")
VOICE = re.compile(r"<v(?:\.[^ >]+)? ([^>]+)>", re.IGNORECASE)
TAGS = re.compile(r"<[^>]+>")


def links_from_item(item):
    result = []
    for child in item:
        if child.tag in {p + "transcript" for p in PREFIXES}:
            url, language = child.get("url"), child.get("language", "")
        elif (
            child.tag == "{http://www.w3.org/2005/Atom}link"
            and child.get("rel") == "transcript"
        ):
            url, language = child.get("href"), child.get("hreflang", "")
        else:
            continue
        mime = (child.get("type") or "").partition(";")[0].strip().lower()
        if url and mime in FORMATS:
            result.append((url.strip(), mime, language.strip().lower()))
    return tuple(dict.fromkeys(result))


def check_url(url, hosts):
    target = urlsplit(url)
    if (
        target.scheme != "https"
        or target.username is not None
        or target.password is not None
        or target.port not in (None, 443)
        or not target.hostname
        or target.hostname.lower() not in hosts
    ):
        raise ValueError("transcript link outside configured HTTPS hosts")


def fetch_link(url, hosts, *, page=False):
    check_url(url, hosts)

    class AllowedRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            check_url(newurl, hosts)
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    req = Request(url, headers={"User-Agent": USER_AGENT})
    with build_opener(AllowedRedirect()).open(req, timeout=22) as response:
        check_url(response.geturl(), hosts)
        if not page and response.headers.get_content_type() in {
            "text/html",
            "application/xhtml+xml",
        }:
            raise ValueError("expected a transcript, received an HTML page")
        content = response.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise ValueError("oversized feed transcript")
        return content.decode(response.headers.get_content_charset() or "utf-8-sig")


def _time(token):
    match = STAMP.fullmatch(token)
    if not match:
        raise ValueError("invalid cue time")
    h, m, s = match.groups()
    if int(m) >= 60 or int(s) >= 60:
        raise ValueError("invalid cue time")
    fraction = token.replace(",", ".").partition(".")[2]
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + float("0." + fraction)


def parse_payload(raw, mime, *, duration=None):
    raw = raw.lstrip("\ufeff \r\n\t").replace("\r\n", "\n").replace("\r", "\n")
    if re.search(
        r"<!doctype\s+html|<html[ >]|<body[ >]|<script[ >]", raw, re.IGNORECASE
    ):
        raise ValueError("HTML in transcript payload")
    ext = FORMATS[mime]
    lines = []
    last = 0
    if ext == "json":
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("segments"), list):
            raise ValueError("unrecognized transcript JSON")
        for seg in obj["segments"]:
            if not isinstance(seg, dict):
                continue
            text = seg.get("body") or seg.get("text")
            if isinstance(text, str) and text.strip():
                speaker = seg.get("speaker")
                lines.append(f"{speaker}: {text}" if speaker else text)
                start = float(seg.get("startTime") or 0)
                end = float(seg.get("endTime") or start)
                if not math.isfinite(end) or not 0 <= start <= end:
                    raise ValueError("invalid segment times")
                last = max(last, end)
    elif ext in {"srt", "vtt"}:
        for block in re.split(r"\n[ \t]*\n", raw):
            rows = [r.strip() for r in block.splitlines()]
            if not rows or rows[0].startswith(("NOTE", "STYLE", "REGION")):
                continue
            marker = next((i for i, line in enumerate(rows[:3]) if "-->" in line), None)
            if marker is None:
                continue
            begin, _, end = rows[marker].partition("-->")
            if not end.strip():
                raise ValueError("missing cue end")
            start, stop = _time(begin.strip()), _time(end.strip().split()[0])
            if stop < start:
                raise ValueError("invalid timestamp range")
            last = max(last, stop)
            body = " ".join(rows[marker + 1 :])
            body = TAGS.sub("", VOICE.sub(r"\1: ", body))
            if body and (not lines or body != lines[-1]):
                lines.append(body)
        if not last:
            raise ValueError("no timed captions")
    else:
        if raw.startswith(("{", '[{"')):
            raise ValueError("JSON served as plain text")
        for line in raw.splitlines():
            line = line.strip()
            if STAMP.fullmatch(line):
                last = max(last, _time(line))
            elif line:
                lines.append(line)
    text = "\n".join(html.unescape(line).strip() for line in lines if line.strip())
    if len(text.split()) < max(20, int((duration or 0) * 0.5)):
        raise ValueError("transcript has too few words for the episode")
    if duration and duration >= 180 and len(text.split()) > duration * 5.5:
        raise ValueError("implausibly long transcript for the episode")
    if (
        duration
        and duration >= 180
        and last
        and not 0.60 * duration <= last <= 1.45 * duration
    ):
        raise ValueError("transcript runtime differs from the episode")
    return text


def from_feed(pipeline, conn, source, episode):
    rows = conn.execute(
        "SELECT url, mime, language FROM feed_transcripts WHERE episode_id=?",
        (episode["episode_id"],),
    ).fetchall()
    language = source.get("language", "en").lower().split("-")[0]
    hosts = {host.lower() for host in source.get("transcript_domains", [])}
    if not hosts:
        hosts = {urlsplit(source["feed_url"]).hostname}
    priority = {"srt": 0, "vtt": 1, "json": 2, "txt": 3}
    valid = [
        (url, mime, lang)
        for url, mime, lang in rows
        if mime in FORMATS and (not lang or lang.split("-")[0] == language)
    ]
    for url, mime, lang in sorted(
        valid, key=lambda v: (not v[2], priority[FORMATS[v[1]]])
    ):
        try:
            raw = fetch_link(url, hosts)
            if any(
                word.casefold() in raw.casefold()
                for word in source.get("forbidden_terms", [])
            ):
                raise ValueError("feed transcript excluded by source policy")
            text = parse_payload(raw, mime, duration=episode.get("duration_seconds"))
        except Exception as exc:
            record_attempt(
                conn,
                episode["episode_id"],
                "rss_transcript",
                url,
                "error",
                error=str(exc)[:250],
                note="feed transcript rejected",
            )
            continue
        path = write_raw_artifact(
            pipeline.artifact_dir, episode, "." + FORMATS[mime], raw, namespace="feed"
        )
        return {
            "content": text,
            "source_type": "rss_transcript",
            "language": lang or language,
            "source_url": url,
            "artifact_path": str(path),
            "audio_path": episode.get("audio_path"),
            "resolution_note": f"Publisher feed {mime} {lang or 'no language tag'}",
        }
    return None
