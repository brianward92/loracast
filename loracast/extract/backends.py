"""LLM backends for extraction.

Both backends take a fully-built prompt and return the model's raw text
response; the runner owns parsing and file writes, so backends stay
interchangeable.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Protocol

DEFAULT_CLI_MODEL = "claude-opus-5-6"
DEFAULT_CLI_EFFORT = "xhigh"
DEFAULT_API_MODEL = DEFAULT_CLI_MODEL


def model_effort(model: str, effort: str | None) -> str | None:
    return effort or (
        DEFAULT_CLI_EFFORT if model.split("[")[0] == DEFAULT_CLI_MODEL else None
    )


class ExtractorBackend(Protocol):
    name: str

    def complete(self, prompt: str, timeout_s: int) -> str: ...


class ClaudeCLIBackend:
    """Drive the Claude Code CLI in print mode. Uses the local subscription;
    no API key needed."""

    name = "cli"

    def __init__(self, model: str | None = None, effort: str | None = None) -> None:
        claude_bin = shutil.which("claude")
        if not claude_bin:
            raise RuntimeError(
                "claude CLI not found on PATH; install Claude Code or use --backend api"
            )
        self.claude_bin = claude_bin
        self.model = model or DEFAULT_CLI_MODEL
        self.effort = model_effort(self.model, effort)

    def complete(self, prompt: str, timeout_s: int) -> str:
        return self.complete_with_meta(prompt, timeout_s)[0]

    def complete_with_meta(self, prompt: str, timeout_s: int) -> tuple[str, dict]:
        """Return the reply and what the CLI reports about the call: the
        resolved model's context window and the token usage."""
        cmd = [
            self.claude_bin,
            "-p",
            "--model",
            self.model,
            "--tools",
            "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--output-format",
            "stream-json",
            "--verbose",
        ]
        if self.effort:
            cmd += ["--effort", self.effort]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            input=prompt,
        )
        if result.returncode != 0:
            response = next(
                (e for e in reversed(_events(result.stdout)) if e["type"] == "result"), {}
            )
            detail = response.get("result") or response.get("stop_reason")
            detail = str(detail or result.stderr or "no error details")[:300]
            raise RuntimeError(f"claude exited {result.returncode}: {detail}")
        reply, meta = parse_cli_stream(result.stdout)
        resolved = meta.get("resolved_models") or []
        if self.model == DEFAULT_CLI_MODEL and {
            m.split("[", 1)[0] for m in resolved
        } != {self.model}:
            raise RuntimeError(f"Expected {self.model}, received {resolved}")
        return reply, meta


def _events(stdout: str) -> list[dict]:
    events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and isinstance(event.get("type"), str):
            events.append(event)
    return events


def parse_cli_stream(stdout: str) -> tuple[str, dict]:
    """Join every assistant message from ``stream-json`` output.

    An interrupted reply arrives as two messages: the text delivered so far,
    then a note about the interruption. The final result holds only the note,
    so reading it alone would lose pairs that were already complete.
    """
    events = _events(stdout)
    if not events:
        return parse_cli_json(stdout)
    final = next((e for e in reversed(events) if e["type"] == "result"), None)
    if final is None:
        raise RuntimeError("claude output ended before its result")
    reply, meta = parse_cli_json(json.dumps(final))
    texts = [
        block["text"]
        for event in events
        if event["type"] == "assistant"
        for block in event["message"]["content"]
        if block.get("type") == "text"
    ]
    return "\n".join(texts) or reply, meta


def parse_cli_json(stdout: str) -> tuple[str, dict]:
    """Split ``claude -p --output-format json`` output into (reply, meta).

    Output that is not the JSON envelope is returned as the reply unchanged.
    """
    try:
        envelope = json.loads(stdout)
    except ValueError:
        return stdout, {}
    if not isinstance(envelope, dict) or "result" not in envelope:
        return stdout, {}
    if envelope.get("is_error"):
        raise RuntimeError(f"claude reported an error: {str(envelope['result'])[:300]}")
    meta: dict = {}
    usage = envelope.get("usage") or {}
    meta["usage"] = {
        key: usage.get(key, 0)
        for key in (
            "input_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "output_tokens",
        )
    }
    models = envelope.get("modelUsage") or {}
    windows = {
        m: v.get("contextWindow") for m, v in models.items() if isinstance(v, dict)
    }
    if windows:
        meta["context_window"] = max(w or 0 for w in windows.values()) or None
        meta["resolved_models"] = sorted(windows)
    return str(envelope["result"]), meta


class AnthropicAPIBackend:
    """Call the Anthropic API directly. Requires the `anthropic` package
    (`pip install loracast[api]`) and ANTHROPIC_API_KEY in the environment."""

    name = "api"

    def __init__(self, model: str | None = None, effort: str | None = None) -> None:
        try:
            import anthropic
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "anthropic package not installed; pip install 'loracast[api]'"
            ) from exc
        self.client = anthropic.Anthropic()
        self.model = model or DEFAULT_API_MODEL
        self.effort = model_effort(self.model, effort)

    def complete(self, prompt: str, timeout_s: int) -> str:
        return self.complete_with_meta(prompt, timeout_s)[0]

    def complete_with_meta(self, prompt: str, timeout_s: int) -> tuple[str, dict]:
        options = {"output_config": {"effort": self.effort}} if self.effort else {}
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
            timeout=timeout_s,
            **options,
        )
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Truncated API response")
        if self.model == DEFAULT_API_MODEL and response.model != DEFAULT_API_MODEL:
            raise RuntimeError(f"Expected {self.model}, received {response.model}")
        usage = {
            key: getattr(response.usage, key, None) or 0
            for key in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens",
            )
        }
        text = "".join(block.text for block in response.content if block.type == "text")
        return text, {"resolved_models": [response.model], "usage": usage}


def get_backend(
    name: str, model: str | None = None, effort: str | None = None
) -> ExtractorBackend:
    if name == "cli":
        return ClaudeCLIBackend(model, effort)
    if name == "api":
        return AnthropicAPIBackend(model, effort)
    raise ValueError(f"unknown backend: {name}")
