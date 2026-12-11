"""LLM backends for extraction.

Both backends take a fully-built prompt and return the model's raw text
response; the runner owns parsing and file writes, so backends stay
interchangeable.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Protocol

DEFAULT_CLI_MODEL = "sonnet"
DEFAULT_API_MODEL = "claude-opus-5"


class ExtractorBackend(Protocol):
    name: str

    def complete(self, prompt: str, timeout_s: int) -> str: ...


def _cli_version(claude_bin: str) -> str | None:
    try:
        out = subprocess.run(
            [claude_bin, "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out.split()[0] if out else None


class ClaudeCLIBackend:
    """Drive the Claude Code CLI in print mode. Uses the local subscription;
    no API key needed."""

    name = "cli"

    def __init__(self, model: str | None = None, effort: str | None = None) -> None:
        claude_bin = os.environ.get("LORACAST_CLAUDE_BIN") or shutil.which("claude")
        if not claude_bin:
            raise RuntimeError(
                "claude CLI not found on PATH; install Claude Code or use --backend api"
            )
        self.claude_bin = claude_bin
        self.cli_version = _cli_version(claude_bin)
        self.model = model or DEFAULT_CLI_MODEL
        self.effort = effort

    def complete(self, prompt: str, timeout_s: int) -> str:
        return self.complete_with_meta(prompt, timeout_s)[0]

    def complete_with_meta(self, prompt: str, timeout_s: int) -> tuple[str, dict]:
        """Return the reply and what the CLI reports about the call: the
        resolved model's context window and the token usage."""
        cmd = [
            self.claude_bin, "-p", prompt, "--model", self.model,
            "--output-format", "json",
        ]
        if self.effort:
            cmd += ["--effort", self.effort]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            tail = ((result.stderr or "") + (result.stdout or "")).strip().splitlines()[-3:]
            raise RuntimeError(f"claude exited {result.returncode}: {tail}")
        return parse_cli_json(result.stdout)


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
    windows = {m: v.get("contextWindow") for m, v in models.items() if isinstance(v, dict)}
    if windows:
        meta["context_window"] = max(w or 0 for w in windows.values()) or None
        meta["resolved_models"] = sorted(windows)
    return str(envelope["result"]), meta


class AnthropicAPIBackend:
    """Call the Anthropic API directly. Requires the `anthropic` package
    (`pip install loracast[api]`) and ANTHROPIC_API_KEY in the environment."""

    name = "api"

    def __init__(self, model: str | None = None) -> None:
        try:
            import anthropic
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "anthropic package not installed; pip install 'loracast[api]'"
            ) from exc
        self.client = anthropic.Anthropic()
        self.model = model or DEFAULT_API_MODEL

    def complete(self, prompt: str, timeout_s: int) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            messages=[{"role": "user", "content": prompt}],
            timeout=timeout_s,
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        )


def get_backend(
    name: str, model: str | None = None, effort: str | None = None
) -> ExtractorBackend:
    if name == "cli":
        return ClaudeCLIBackend(model, effort)
    if name == "api":
        return AnthropicAPIBackend(model)
    raise ValueError(f"unknown backend: {name}")
