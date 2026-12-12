#!/usr/bin/env python3
"""AI Horde Text Worker v2 for llm-asm --serve (pure Python 3 stdlib)."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import email.utils
import json
import logging
import os
import random
import re
import signal
import socket
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

CLIENT_AGENT = "llm-asm-horde-worker:1.0:https://github.com/soyelmismo/llm.asm"
DEFAULT_BACKEND_URL = "http://127.0.0.1:8080"
DEFAULT_HORDE_URL = "https://aihorde.net"
DEFAULT_MAX_LENGTH = 512
DEFAULT_POLL_INTERVAL = 1.5
DEFAULT_REQUEST_TIMEOUT = 300.0
MAX_BACKOFF_SECONDS = 30.0
MAX_STOP_SEQUENCES = 4
DEFAULT_SUBMIT_RETRIES = 5
DEFAULT_FAULTED_SUBMIT_RETRIES = 2
DEFAULT_PROMPT_FORMAT = "auto-chatml"
CHATML_STOPS = ("<|im_end|>", "<|endoftext|>")
CHAT_FEATURES = ("seed", "tools", "prompt_overflow_refused")
VALID_CHAT_FINISH_REASONS = frozenset({"stop", "length", "tool_calls"})
OVERFLOW_CHARS_PER_TOKEN_UPPER = 5
DEFAULT_PROGRESS_INTERVAL = 1.0
DEFAULT_PROGRESS_RETRY_DELAY = 0.5
PROMPT_PRETRIM_CHARS_PER_TOKEN = 6
PROMPT_RETRY_JUMP_CHARS_PER_TOKEN = 3
PROMPT_TRUNCATE_SHRINK_FACTOR = 0.75
MAX_PROMPT_TRUNCATE_RETRIES = 8
MAINTENANCE_BACKOFF_BASE = 60.0
MAINTENANCE_BACKOFF_MAX = 300.0
AUTO_MAINTENANCE_COOLDOWN_SECONDS = 300.0
AUTO_MAINTENANCE_MAX_PER_HOUR = 3
_OVERFLOW_ERROR_KEYWORDS = (
    "context",
    "overflow",
    "too long",
    "exceed",
    "max_seq",
    "max_context",
    "prompt",
)
_KOBOLD_TAG_RE = re.compile(r"(\{\{\[(?:INPUT|OUTPUT)\]\}\})")
_CHAT_ROLE_LINE_RE = re.compile(
    r"^[ \t]*(User|Human|You|KoboldAI|Assistant|AI|Bot)[ \t]*(?::[ \t]*(.*)|[ \t]*)$",
    re.IGNORECASE,
)
_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_USER_ROLES = frozenset({"user", "human", "you"})


class FatalAuthError(RuntimeError):
    """Raised when AI Horde rejects the API key (HTTP 401/403)."""


class WorkerMaintenanceError(RuntimeError):
    """Raised when AI Horde reports the worker is in maintenance mode (HTTP 403)."""

    def __init__(self, message: str, auto_triggered: bool = False) -> None:
        super().__init__(message)
        self.auto_triggered: bool = bool(auto_triggered)


class RetryableHttpError(RuntimeError):
    """Raised on transient HTTP 429/5xx or network failures."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class BackendError(RuntimeError):
    """Raised when the local llm-asm backend fails or returns invalid data."""


class PromptOverflowError(BackendError):
    """Raised when a chat prompt exceeds the worker's max_context_length."""


@dataclass(frozen=True)
class BackendHealth:
    model: str
    max_seq: int
    max_slots: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CompletionResult:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class ChatCompletionResult:
    message: dict[str, Any]
    finish_reason: str = "stop"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cancelled: bool = False
    progress_posts: int = 0


def _parse_optional_token_count(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


@dataclass(frozen=True)
class WorkerConfig:
    backend_url: str
    horde_url: str
    api_key: str
    worker_name: str
    horde_model: str
    max_length: int
    max_context_length: int
    threads: int
    nsfw: bool = False
    priority_usernames: list[str] = field(default_factory=list)
    poll_interval: float = DEFAULT_POLL_INTERVAL
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT
    client_agent: str = CLIENT_AGENT
    bridge_agent: str = CLIENT_AGENT
    bridge_version: int = 1
    prompt_format: str = DEFAULT_PROMPT_FORMAT
    enable_thinking: bool = False
    chat_jobs: bool = True
    prompt_jobs: bool = True
    progress_interval: float = DEFAULT_PROGRESS_INTERVAL

    def safe_summary(self) -> dict[str, Any]:
        return {
            "backend_url": self.backend_url,
            "horde_url": self.horde_url,
            "api_key": "***" if self.api_key else "<unset>",
            "worker_name": self.worker_name,
            "horde_model": self.horde_model,
            "max_length": self.max_length,
            "max_context_length": self.max_context_length,
            "threads": self.threads,
            "nsfw": self.nsfw,
            "priority_usernames": list(self.priority_usernames),
            "poll_interval": self.poll_interval,
            "request_timeout": self.request_timeout,
            "client_agent": self.client_agent,
            "bridge_version": self.bridge_version,
            "prompt_format": self.prompt_format,
            "enable_thinking": self.enable_thinking,
            "chat_jobs": self.chat_jobs,
            "prompt_jobs": self.prompt_jobs,
        }


def mask_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "***")


class ApiKeyMaskFilter(logging.Filter):
    """Scrubs the AI Horde API key from log record fields (defense in depth)."""

    def __init__(self, secret: str) -> None:
        super().__init__()
        self._secret = secret

    def filter(self, record: logging.LogRecord) -> bool:
        if not self._secret:
            return True
        if isinstance(record.msg, str):
            record.msg = mask_secret(record.msg, self._secret)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: mask_secret(v, self._secret) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
            elif isinstance(record.args, tuple):
                record.args = tuple(
                    mask_secret(a, self._secret) if isinstance(a, str) else a
                    for a in record.args
                )
        if record.exc_text:
            record.exc_text = mask_secret(record.exc_text, self._secret)
        return True


class ApiKeyMaskFormatter(logging.Formatter):
    """Formatter that masks the AI Horde API key across formatted messages and tracebacks."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        secret: str = "",
    ) -> None:
        super().__init__(fmt=fmt, datefmt=datefmt)
        self._secret = secret

    def format(self, record: logging.LogRecord) -> str:
        return mask_secret(super().format(record), self._secret)


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None
    try:
        val = float(raw_str)
        return max(0.0, val)
    except (TypeError, ValueError):
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw_str)
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def http_json_request(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    secret_to_mask: str = "",
) -> tuple[int, dict[str, Any]]:
    data: bytes | None = None
    req_headers = dict(headers or {})
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req_headers.setdefault("Accept", "application/json")
    req_headers.setdefault("User-Agent", CLIENT_AGENT)

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", resp.getcode()))
            raw_body = resp.read().decode("utf-8", errors="replace")
            if not raw_body.strip():
                return status, {}
            return status, json.loads(raw_body)
    except urllib.error.HTTPError as exc:
        try:
            status = int(exc.code)
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                err_body = ""
            raw_err_body = mask_secret(err_body, secret_to_mask)
            err_body = raw_err_body[:300]
            retry_after = _parse_retry_after(exc.headers)
        finally:
            exc.close()
        msg = f"HTTP {status} from {mask_secret(url, secret_to_mask)}: {err_body}"
        if status == 403:
            rc = ""
            if raw_err_body.strip():
                try:
                    err_json = json.loads(raw_err_body)
                    if isinstance(err_json, dict):
                        rc = str(err_json.get("rc") or "")
                except json.JSONDecodeError:
                    rc = ""
            err_lower = raw_err_body.lower()
            if (
                rc == "WorkerMaintenance"
                or "workermaintenance" in err_lower
                or "maintenance mode" in err_lower
            ):
                auto_triggered = "dropping too many jobs" in err_lower
                raise WorkerMaintenanceError(
                    msg, auto_triggered=auto_triggered
                ) from None
        if status in (401, 403):
            raise FatalAuthError(msg) from None
        if status == 429 or status >= 500:
            raise RetryableHttpError(
                msg, status_code=status, retry_after=retry_after
            ) from None
        raise RuntimeError(msg) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = mask_secret(str(exc), secret_to_mask)
        raise RetryableHttpError(
            f"Network error calling {mask_secret(url, secret_to_mask)}: {reason}"
        ) from None
    except json.JSONDecodeError as exc:
        err_msg = mask_secret(str(exc), secret_to_mask)
        raise RuntimeError(
            f"Invalid JSON from {mask_secret(url, secret_to_mask)}: {err_msg}"
        ) from None


def fetch_backend_health(
    backend_url: str, timeout: float = 15.0
) -> BackendHealth:
    base = backend_url.rstrip("/")
    try:
        _, body = http_json_request(f"{base}/health", method="GET", timeout=timeout)
    except Exception as exc:
        raise BackendError(f"Failed to query backend /health: {exc}") from exc

    if not isinstance(body, dict):
        raise BackendError("Backend /health returned non-object JSON")

    model = str(body.get("model") or "llm-asm")
    try:
        max_seq = int(body.get("max_seq") or 4096)
    except (TypeError, ValueError):
        max_seq = 4096
    try:
        max_slots = int(body.get("max_slots") or 1)
    except (TypeError, ValueError):
        max_slots = 1

    return BackendHealth(
        model=model,
        max_seq=max(64, max_seq),
        max_slots=max(1, max_slots),
        raw=body,
    )


def normalize_stop_sequences(raw: Any) -> list[str]:
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, (list, tuple)) else []
    cleaned: list[str] = []
    for item in items:
        if isinstance(item, str) and item != "":
            cleaned.append(item)
            if len(cleaned) >= MAX_STOP_SEQUENCES:
                break
    return cleaned


def _parse_seed(raw_seed: Any) -> int:
    if raw_seed is not None and raw_seed != "":
        try:
            val = int(raw_seed)
            if val >= 0:
                return val
        except (TypeError, ValueError):
            pass
    return random.randint(1, 2**31 - 1)


def _assistant_open_turn(enable_thinking: bool) -> str:
    if enable_thinking:
        return "<|im_start|>assistant\n"
    return "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _render_chatml_turns(
    system_text: str,
    turns: list[tuple[str, str]],
    enable_thinking: bool,
) -> str:
    out: list[str] = []
    if system_text:
        out.append(f"<|im_start|>system\n{system_text}<|im_end|>\n")

    opened_assistant = False
    for idx, (role, content) in enumerate(turns):
        is_last = idx == len(turns) - 1
        if is_last and role == "assistant":
            if content:
                out.append(f"{_assistant_open_turn(enable_thinking)}{content}")
            else:
                out.append(_assistant_open_turn(enable_thinking))
            opened_assistant = True
        elif content:
            out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

    if not opened_assistant:
        out.append(_assistant_open_turn(enable_thinking))
    return "".join(out)


def adapt_prompt_for_chatml(
    prompt: str, enable_thinking: bool = False
) -> tuple[str, list[str]]:
    extra_stops = list(CHATML_STOPS)

    # 1. Already formatted in ChatML -> passthrough unmodified
    if "<|im_start|>" in prompt:
        return prompt, extra_stops

    # 2. KoboldAI Lite {{[INPUT]}} / {{[OUTPUT]}} markers
    if "{{[INPUT]}}" in prompt or "{{[OUTPUT]}}" in prompt:
        parts = _KOBOLD_TAG_RE.split(prompt)
        system_text = parts[0].strip()
        turns: list[tuple[str, str]] = []
        for i in range(1, len(parts), 2):
            tag = parts[i]
            content = parts[i + 1].strip() if i + 1 < len(parts) else ""
            role = "user" if tag == "{{[INPUT]}}" else "assistant"
            turns.append((role, content))
        return _render_chatml_turns(system_text, turns, enable_thinking), extra_stops

    # 3. Chat transcript headers (User/Human/You & KoboldAI/Assistant/AI/Bot)
    lines = prompt.splitlines()
    matches: list[tuple[int, str, str, bool, bool]] = []
    first_non_empty_idx: int | None = None
    fence_char: str | None = None
    fence_len = 0
    for idx, line in enumerate(lines):
        if first_non_empty_idx is None and line.strip():
            first_non_empty_idx = idx

        if fence_char is not None:
            stripped = line.strip()
            if len(stripped) >= fence_len and set(stripped) == {fence_char}:
                fence_char = None
                fence_len = 0
            continue

        fm = _FENCE_OPEN_RE.match(line)
        if fm:
            token = fm.group(1)
            # Ignore single-line inline backtick spans (CommonMark: backtick info strings cannot contain `)
            if not (token[0] == "`" and "`" in line[fm.end() :]):
                fence_char = token[0]
                fence_len = len(token)
                continue

        m = _CHAT_ROLE_LINE_RE.match(line)
        if m:
            role_raw = m.group(1).lower()
            role = "user" if role_raw in _USER_ROLES else "assistant"
            has_colon = m.group(2) is not None
            inline = (m.group(2) or "").strip()
            is_col0 = not line.startswith((" ", "\t"))
            matches.append((idx, role, inline, has_colon, is_col0))

    roles_found = {entry[1] for entry in matches}
    is_chat_transcript = ("user" in roles_found and "assistant" in roles_found) or (
        len(matches) == 1
        and matches[0][1] == "user"
        and matches[0][3]
        and matches[0][4]
        and matches[0][0] == first_non_empty_idx
    )

    if is_chat_transcript:
        first_idx = matches[0][0]
        system_text = "\n".join(lines[:first_idx]).strip()
        turns = []
        for m_i, (line_idx, role, inline, _has_colon, _is_col0) in enumerate(matches):
            next_idx = matches[m_i + 1][0] if m_i + 1 < len(matches) else len(lines)
            body_lines: list[str] = []
            if inline:
                body_lines.append(inline)
            if line_idx + 1 < next_idx:
                body_lines.extend(lines[line_idx + 1 : next_idx])
            turns.append((role, "\n".join(body_lines).strip()))
        return _render_chatml_turns(system_text, turns, enable_thinking), extra_stops

    # 4. Generic raw prompt -> wrap as single user turn + open assistant turn
    wrapped = f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n{_assistant_open_turn(enable_thinking)}"
    return wrapped, extra_stops


def strip_residual_chatml_suffix(text: str) -> str:
    changed = True
    while changed:
        changed = False
        for tok in CHATML_STOPS:
            if text.endswith(tok):
                text = text[: -len(tok)]
                changed = True
            elif text.rstrip().endswith(tok):
                text = text[: text.rfind(tok)]
                changed = True
    return text


def _merge_stop_sequences(
    priority_stops: list[str], extra_stops: list[str]
) -> list[str]:
    merged: list[str] = []
    for item in priority_stops + extra_stops:
        if isinstance(item, str) and item != "" and item not in merged:
            merged.append(item)
            if len(merged) >= MAX_STOP_SEQUENCES:
                break
    return merged


def truncate_prompt_left(prompt: str, target_chars: int) -> str:
    """Keep the rightmost target_chars of prompt, snapping to a clean ChatML/newline/space boundary."""
    if not prompt:
        return ""
    if target_chars <= 0:
        return prompt[-1:]
    if len(prompt) <= target_chars:
        return prompt

    tail = prompt[-target_chars:]
    snap_window = min(256, max(1, target_chars // 10))

    if "<|im_start|>" in prompt or "<|im_end|>" in prompt:
        start_idx = tail.find("<|im_start|>")
        if start_idx == 0:
            return tail
        if start_idx > 0:
            candidate = tail[start_idx:]
            nl = candidate.find("\n")
            if (
                (start_idx < snap_window or len(candidate) >= target_chars // 2)
                and nl != -1
                and candidate[nl + 1 :].strip() != ""
            ):
                return candidate
        end_idx = tail.find("<|im_end|>")
        if end_idx != -1 and end_idx < snap_window:
            candidate = tail[end_idx + len("<|im_end|>") :].lstrip("\r\n")
            if candidate.strip():
                return candidate

    prefix = tail[:snap_window]

    nl_idx = prefix.find("\n")
    if nl_idx != -1:
        candidate = tail[nl_idx + 1 :]
        if candidate.strip():
            return candidate

    sp_idx = prefix.find(" ")
    if sp_idx != -1:
        candidate = tail[sp_idx + 1 :]
        if candidate.strip():
            return candidate

    return tail


def map_horde_job_to_completion(
    job_payload: dict[str, Any],
    worker_max_length: int,
    prompt_format: str = DEFAULT_PROMPT_FORMAT,
    enable_thinking: bool = False,
) -> tuple[dict[str, Any], int]:
    prompt = str(job_payload.get("prompt") or "")
    extra_stops: list[str] = []
    if prompt_format == "auto-chatml":
        prompt, extra_stops = adapt_prompt_for_chatml(
            prompt, enable_thinking=enable_thinking
        )

    raw_max_len = job_payload.get("max_length", worker_max_length)
    try:
        max_tokens = int(raw_max_len)
    except (TypeError, ValueError):
        max_tokens = worker_max_length
    max_tokens = max(1, min(max_tokens, max(1, worker_max_length)))

    seed = _parse_seed(job_payload.get("seed"))

    req: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }

    if job_payload.get("temperature") is not None:
        req["temperature"] = float(job_payload["temperature"])
    if job_payload.get("top_p") is not None:
        req["top_p"] = float(job_payload["top_p"])
    if job_payload.get("top_k") is not None:
        req["top_k"] = int(job_payload["top_k"])

    rep_pen = job_payload.get("rep_pen")
    if rep_pen is None:
        rep_pen = job_payload.get("repetition_penalty")
    if rep_pen is not None:
        req["repetition_penalty"] = float(rep_pen)

    raw_job_stops = normalize_stop_sequences(
        job_payload.get("stop_sequence")
        if job_payload.get("stop_sequence") is not None
        else job_payload.get("stop")
    )
    stops = _merge_stop_sequences(extra_stops, raw_job_stops)
    if stops:
        req["stop"] = stops

    return req, seed


def normalize_chat_messages(raw_messages: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_messages, list) or not raw_messages:
        raise BackendError("Chat job payload missing non-empty 'messages' list")
    normalized: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            raise BackendError("Chat job message entry must be an object")
        role = str(item.get("role") or "user")
        raw_content = item.get("content")
        if isinstance(raw_content, list):
            text_parts: list[str] = []
            for part in raw_content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict):
                    part_type = part.get("type")
                    if (part_type == "text" or part_type is None) and isinstance(
                        part.get("text"), str
                    ):
                        text_parts.append(part["text"])
            content = "".join(text_parts)
        elif raw_content is None:
            content = ""
        else:
            content = str(raw_content)

        msg: dict[str, Any] = {"role": role, "content": content}
        if "tool_calls" in item and item["tool_calls"] is not None:
            msg["tool_calls"] = item["tool_calls"]
        if "tool_call_id" in item and item["tool_call_id"] is not None:
            msg["tool_call_id"] = str(item["tool_call_id"])
        if "name" in item and item["name"] is not None:
            msg["name"] = str(item["name"])
        normalized.append(msg)
    return normalized


def _estimate_chat_prompt_chars(
    messages: list[dict[str, Any]], tools: list[Any] | None
) -> int:
    total = 0
    for msg in messages:
        total += len(msg.get("content") or "")
        if "tool_calls" in msg:
            try:
                total += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
            except (TypeError, ValueError):
                pass
    if tools:
        try:
            total += len(json.dumps(tools, ensure_ascii=False))
        except (TypeError, ValueError):
            pass
    return total


def map_horde_chat_job_to_request(
    job: dict[str, Any], cfg: WorkerConfig
) -> tuple[dict[str, Any], int]:
    job_payload = job.get("payload") if isinstance(job.get("payload"), dict) else job
    messages = normalize_chat_messages(job_payload.get("messages"))

    tools = job_payload.get("tools")
    valid_tools = tools if isinstance(tools, list) and len(tools) > 0 else None

    total_chars = _estimate_chat_prompt_chars(messages, valid_tools)
    if total_chars > cfg.max_context_length * OVERFLOW_CHARS_PER_TOKEN_UPPER:
        raise PromptOverflowError(
            f"Estimated chat prompt size ({total_chars} chars) exceeds "
            f"max_context_length ({cfg.max_context_length})"
        )

    raw_max_len = job_payload.get("max_length")
    if raw_max_len is None:
        raw_max_len = job_payload.get("max_tokens", cfg.max_length)
    try:
        max_tokens = int(raw_max_len)
    except (TypeError, ValueError):
        max_tokens = cfg.max_length
    max_tokens = max(1, min(max_tokens, max(1, cfg.max_length)))

    seed = _parse_seed(job_payload.get("seed"))

    req: dict[str, Any] = {
        "model": cfg.horde_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "seed": seed,
        "enable_thinking": bool(cfg.enable_thinking),
        "stream": False,
    }
    if valid_tools is not None:
        req["tools"] = valid_tools

    if job_payload.get("temperature") is not None:
        req["temperature"] = float(job_payload["temperature"])
    if job_payload.get("top_p") is not None:
        req["top_p"] = float(job_payload["top_p"])
    if job_payload.get("top_k") is not None:
        req["top_k"] = int(job_payload["top_k"])

    rep_pen = job_payload.get("rep_pen")
    if rep_pen is None:
        rep_pen = job_payload.get("repetition_penalty")
    if rep_pen is not None:
        req["repetition_penalty"] = float(rep_pen)

    raw_stops = normalize_stop_sequences(
        job_payload.get("stop_sequence")
        if job_payload.get("stop_sequence") is not None
        else job_payload.get("stop")
    )
    if raw_stops:
        req["stop"] = raw_stops[:MAX_STOP_SEQUENCES]

    return req, seed


def build_pop_payload(cfg: WorkerConfig) -> dict[str, Any]:
    if not cfg.chat_jobs and not cfg.prompt_jobs:
        raise ValueError("Cannot disable both chat_jobs and prompt_jobs")
    payload: dict[str, Any] = {
        "name": cfg.worker_name,
        "models": [cfg.horde_model],
        "max_length": cfg.max_length,
        "max_context_length": cfg.max_context_length,
        "threads": cfg.threads,
        "bridge_agent": cfg.bridge_agent,
        "bridge_version": cfg.bridge_version,
        "nsfw": cfg.nsfw,
        "priority_usernames": list(cfg.priority_usernames),
        "softprompts": [],
    }
    if cfg.chat_jobs:
        if ":" in cfg.horde_model:
            raise ValueError(
                f"Invalid model_id '{cfg.horde_model}': ':' is not allowed when chat_jobs is enabled"
            )
        payload["chat_jobs"] = True
        payload["prompt_jobs"] = bool(cfg.prompt_jobs)
        payload["chat_features"] = list(CHAT_FEATURES)
        payload["chat_limits"] = {
            "max_context_length": cfg.max_context_length,
            "max_length": cfg.max_length,
        }
        payload["model_id"] = cfg.horde_model
        payload["image_transports"] = []
    return payload


def compute_backoff_seconds(
    attempt: int,
    base: float = 1.0,
    cap: float = MAX_BACKOFF_SECONDS,
    retry_after: float | None = None,
) -> float:
    exp_delay = min(cap, base * (2.0 ** min(max(0, attempt - 1), 10)))
    jittered = random.uniform(0.5, 1.0) * exp_delay
    if retry_after is not None:
        return min(cap, max(jittered, retry_after))
    return jittered


class HordeWorker:
    """Concurrent AI Horde Text Worker v2 backed by llm-asm --serve."""

    def __init__(
        self,
        cfg: WorkerConfig,
        logger: logging.Logger | None = None,
    ) -> None:
        self.cfg = cfg
        self.log = logger or logging.getLogger("horde_worker")
        self._stop_event = threading.Event()
        self._stop_signal: int | None = None
        self._fatal_auth_error: FatalAuthError | None = None
        self._slot_sem = threading.BoundedSemaphore(cfg.threads)
        self._horde_headers = {
            "apikey": cfg.api_key,
            "Client-Agent": cfg.client_agent,
            "User-Agent": cfg.client_agent,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        self._stats_lock = threading.Lock()
        self.completed_jobs = 0
        self.faulted_jobs = 0
        self._worker_id: str | None = None
        self._auto_maint_timestamps: list[float] = []

    def request_stop(self) -> None:
        self._stop_event.set()

    def pop_job(self) -> dict[str, Any] | None:
        url = f"{self.cfg.horde_url.rstrip('/')}/api/v2/generate/text/pop"
        _, body = http_json_request(
            url,
            method="POST",
            payload=build_pop_payload(self.cfg),
            headers=self._horde_headers,
            timeout=30.0,
            secret_to_mask=self.cfg.api_key,
        )
        if not isinstance(body, dict) or not body.get("id"):
            if isinstance(body, dict) and body.get("skipped"):
                self.log.debug("AI Horde /pop skipped: %s", body.get("skipped"))
            return None
        return body

    def generate_completion(self, completion_req: dict[str, Any]) -> CompletionResult:
        url = f"{self.cfg.backend_url.rstrip('/')}/v1/completions"
        try:
            _, body = http_json_request(
                url,
                method="POST",
                payload=completion_req,
                timeout=self.cfg.request_timeout,
                secret_to_mask=self.cfg.api_key,
            )
        except Exception as exc:
            raise BackendError(str(exc)) from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise BackendError("Backend /v1/completions returned empty choices")
        first = choices[0]
        if not isinstance(first, dict) or "text" not in first:
            raise BackendError("Backend /v1/completions choice missing 'text'")
        text = str(first["text"])
        if self.cfg.prompt_format == "auto-chatml":
            text = strip_residual_chatml_suffix(text)
        usage = body.get("usage") if isinstance(body, dict) else None
        prompt_tokens = (
            _parse_optional_token_count(usage.get("prompt_tokens"))
            if isinstance(usage, dict)
            else None
        )
        completion_tokens = (
            _parse_optional_token_count(usage.get("completion_tokens"))
            if isinstance(usage, dict)
            else None
        )
        return CompletionResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    @staticmethod
    def _is_overflow_error_text(msg: str) -> bool:
        msg_lower = msg.lower()
        return "http 400" in msg_lower and any(
            kw in msg_lower for kw in _OVERFLOW_ERROR_KEYWORDS
        )

    def _infer_prompt_with_truncation(
        self, job_id: str, job_payload: dict[str, Any]
    ) -> tuple[CompletionResult, int]:
        raw_prompt = str(job_payload.get("prompt") or "")
        orig_chars = len(raw_prompt)
        cur_prompt = raw_prompt
        truncated = False

        pretrim_limit = self.cfg.max_context_length * PROMPT_PRETRIM_CHARS_PER_TOKEN
        if len(cur_prompt) > pretrim_limit:
            cur_prompt = truncate_prompt_left(cur_prompt, pretrim_limit)
            truncated = len(cur_prompt) < orig_chars

        for attempt in range(MAX_PROMPT_TRUNCATE_RETRIES + 1):
            attempt_payload = dict(job_payload)
            attempt_payload["prompt"] = cur_prompt
            comp_req, seed = map_horde_job_to_completion(
                attempt_payload,
                self.cfg.max_length,
                prompt_format=self.cfg.prompt_format,
                enable_thinking=self.cfg.enable_thinking,
            )
            try:
                comp_res = self.generate_completion(comp_req)
            except BackendError as exc:
                if not self._is_overflow_error_text(str(exc)):
                    raise
                if attempt >= MAX_PROMPT_TRUNCATE_RETRIES or len(cur_prompt) <= 1:
                    raise
                jump_limit = (
                    self.cfg.max_context_length * PROMPT_RETRY_JUMP_CHARS_PER_TOKEN
                )
                if attempt == 0 and len(cur_prompt) > jump_limit:
                    next_chars = jump_limit
                else:
                    next_chars = max(
                        1,
                        min(
                            len(cur_prompt) - 1,
                            int(len(cur_prompt) * PROMPT_TRUNCATE_SHRINK_FACTOR),
                        ),
                    )
                new_prompt = truncate_prompt_left(cur_prompt, next_chars)
                if len(new_prompt) >= len(cur_prompt):
                    new_prompt = cur_prompt[-(len(cur_prompt) - 1) :]
                self.log.warning(
                    "Job %s prompt overflow on attempt %d/%d (%d -> %d chars); retrying after left-truncation",
                    job_id,
                    attempt + 1,
                    MAX_PROMPT_TRUNCATE_RETRIES + 1,
                    len(cur_prompt),
                    len(new_prompt),
                )
                cur_prompt = new_prompt
                truncated = True
                continue

            if truncated or attempt > 0:
                self.log.warning(
                    "Job %s succeeded after left-truncating prompt (%d -> %d chars, attempts=%d)",
                    job_id,
                    orig_chars,
                    len(cur_prompt),
                    attempt + 1,
                )
            return comp_res, seed

        raise BackendError("Exhausted prompt truncation retries")

    def _try_clear_auto_maintenance(self) -> bool:
        if self._stop_event.is_set():
            return False
        now = time.monotonic()
        self._auto_maint_timestamps = [
            ts for ts in self._auto_maint_timestamps if (now - ts) < 3600.0
        ]
        if self._auto_maint_timestamps:
            since_last = now - self._auto_maint_timestamps[-1]
            if since_last < AUTO_MAINTENANCE_COOLDOWN_SECONDS:
                self.log.warning(
                    "Skipping auto-maintenance clear for '%s': cooldown active (%.0fs remaining)",
                    self.cfg.worker_name,
                    AUTO_MAINTENANCE_COOLDOWN_SECONDS - since_last,
                )
                return False
        if len(self._auto_maint_timestamps) >= AUTO_MAINTENANCE_MAX_PER_HOUR:
            self.log.warning(
                "Skipping auto-maintenance clear for '%s': hourly limit (%d/h) reached",
                self.cfg.worker_name,
                AUTO_MAINTENANCE_MAX_PER_HOUR,
            )
            return False

        # Consume rate-limit slot before issuing any HTTP requests so failed attempts also respect limits
        self._auto_maint_timestamps.append(now)

        base = self.cfg.horde_url.rstrip("/")
        try:
            if self._worker_id is None:
                _, user_info = http_json_request(
                    f"{base}/api/v2/find_user",
                    method="GET",
                    headers=self._horde_headers,
                    timeout=15.0,
                    secret_to_mask=self.cfg.api_key,
                )
                worker_ids = (
                    user_info.get("worker_ids") if isinstance(user_info, dict) else None
                )
                if isinstance(worker_ids, list):
                    for wid in worker_ids:
                        if self._stop_event.is_set():
                            return False
                        if not wid:
                            continue
                        try:
                            _, w_info = http_json_request(
                                f"{base}/api/v2/workers/{wid}",
                                method="GET",
                                headers=self._horde_headers,
                                timeout=15.0,
                                secret_to_mask=self.cfg.api_key,
                            )
                        except Exception as exc:
                            self.log.warning(
                                "Failed to inspect worker %s while resolving '%s': %s",
                                wid,
                                self.cfg.worker_name,
                                mask_secret(str(exc), self.cfg.api_key),
                            )
                            continue
                        if (
                            isinstance(w_info, dict)
                            and w_info.get("name") == self.cfg.worker_name
                        ):
                            self._worker_id = str(wid)
                            break
                if self._worker_id is None:
                    self.log.warning(
                        "Could not resolve worker_id for '%s' to clear auto-maintenance",
                        self.cfg.worker_name,
                    )
                    return False

            if self._stop_event.is_set():
                return False

            try:
                http_json_request(
                    f"{base}/api/v2/workers/{self._worker_id}",
                    method="PUT",
                    payload={"maintenance": False},
                    headers=self._horde_headers,
                    timeout=15.0,
                    secret_to_mask=self.cfg.api_key,
                )
            except Exception as exc:
                if not isinstance(exc, RetryableHttpError):
                    self._worker_id = None
                raise

            self.log.warning(
                "Cleared auto-triggered maintenance mode for worker '%s' (id=%s)",
                self.cfg.worker_name,
                self._worker_id,
            )
            return True
        except Exception as exc:
            self.log.warning(
                "Failed to clear auto-maintenance for worker '%s': %s",
                self.cfg.worker_name,
                mask_secret(str(exc), self.cfg.api_key),
            )
            return False

    def post_chat_progress(
        self,
        job_id: str,
        seq: int,
        delta: dict[str, str],
        retry_delay: float = DEFAULT_PROGRESS_RETRY_DELAY,
    ) -> str:
        """POST /api/v2/generate/text/progress.

        Returns one of: "ok", "cancelled", "disable".
        Never raises: transient failures retry once with the same seq/delta,
        then degrade cleanly to "disable" so the job still finishes via /submit.
        """
        if not delta:
            return "ok"
        url = f"{self.cfg.horde_url.rstrip('/')}/api/v2/generate/text/progress"
        payload = {"id": job_id, "seq": seq, "delta": delta}
        data = json.dumps(payload).encode("utf-8")
        headers = dict(self._horde_headers)

        for attempt in range(2):
            req = urllib.request.Request(
                url, data=data, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    body: dict[str, Any] = {}
                    if raw_body.strip():
                        try:
                            parsed = json.loads(raw_body)
                            if isinstance(parsed, dict):
                                body = parsed
                        except json.JSONDecodeError:
                            body = {}
                    if body.get("cancelled") is True:
                        return "cancelled"
                    return "ok"
            except urllib.error.HTTPError as exc:
                try:
                    status = int(exc.code)
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")
                    except Exception:
                        err_body = ""
                finally:
                    exc.close()
                rc = ""
                if err_body.strip():
                    try:
                        err_json = json.loads(err_body)
                        if isinstance(err_json, dict):
                            rc = str(err_json.get("rc") or "")
                    except json.JSONDecodeError:
                        rc = ""
                if status == 404 and rc == "ChatJobAborted":
                    return "cancelled"
                if status == 429 or status >= 500:
                    if attempt == 0:
                        if retry_delay > 0:
                            time.sleep(retry_delay)
                        continue
                    self.log.warning(
                        "Progress HTTP %d for job %s (seq=%d) persisted after retry; disabling progress",
                        status,
                        job_id,
                        seq,
                    )
                    return "disable"
                self.log.debug(
                    "Disabling progress for job %s (HTTP %d, rc=%s)",
                    job_id,
                    status,
                    rc or "<none>",
                )
                return "disable"
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == 0:
                    if retry_delay > 0:
                        time.sleep(retry_delay)
                    continue
                self.log.warning(
                    "Progress network error for job %s (seq=%d) persisted after retry (%s); disabling progress",
                    job_id,
                    seq,
                    mask_secret(str(exc), self.cfg.api_key),
                )
                return "disable"
            except Exception as exc:
                self.log.warning(
                    "Unexpected progress error for job %s (%s); disabling progress",
                    job_id,
                    mask_secret(str(exc), self.cfg.api_key),
                )
                return "disable"
        return "disable"

    def generate_chat_completion_stream(
        self, job_id: str, req_payload: dict[str, Any]
    ) -> ChatCompletionResult:
        url = f"{self.cfg.backend_url.rstrip('/')}/v1/chat/completions"
        stream_req = dict(req_payload)
        stream_req["stream"] = True
        data = json.dumps(stream_req).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": CLIENT_AGENT,
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        full_content_parts: list[str] = []
        full_reasoning_parts: list[str] = []
        pending_content_parts: list[str] = []
        pending_reasoning_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        finish_reason_raw = ""
        prompt_tokens: int | None = None
        completion_tokens: int | None = None

        progress_enabled = True
        seq = 1
        progress_posts = 0
        cancelled = False
        last_progress_ts = time.monotonic()
        interval = max(0.0, float(self.cfg.progress_interval))

        def _flush_progress(force: bool = False) -> bool:
            nonlocal progress_enabled, seq, progress_posts, cancelled, last_progress_ts
            if not progress_enabled:
                return False
            delta: dict[str, str] = {}
            c_chunk = "".join(pending_content_parts)
            r_chunk = "".join(pending_reasoning_parts)
            if c_chunk:
                delta["content"] = c_chunk
            if r_chunk:
                delta["reasoning_content"] = r_chunk
            if not delta:
                return False
            now = time.monotonic()
            if not force and (now - last_progress_ts) < interval:
                return False
            outcome = self.post_chat_progress(job_id, seq, delta)
            if outcome == "ok":
                seq += 1
                progress_posts += 1
                last_progress_ts = time.monotonic()
                pending_content_parts.clear()
                pending_reasoning_parts.clear()
                return False
            if outcome == "cancelled":
                cancelled = True
                progress_enabled = False
                return True
            progress_enabled = False
            pending_content_parts.clear()
            pending_reasoning_parts.clear()
            return False

        try:
            with urllib.request.urlopen(req, timeout=self.cfg.request_timeout) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, dict):
                        continue

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        pt = _parse_optional_token_count(usage.get("prompt_tokens"))
                        ct = _parse_optional_token_count(usage.get("completion_tokens"))
                        if pt is not None:
                            prompt_tokens = pt
                        if ct is not None:
                            completion_tokens = ct

                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        choice0 = choices[0]
                        if isinstance(choice0, dict):
                            fr = choice0.get("finish_reason")
                            if isinstance(fr, str) and fr.strip():
                                finish_reason_raw = fr.strip().lower()
                            delta_obj = choice0.get("delta")
                            if isinstance(delta_obj, dict):
                                c_val = delta_obj.get("content")
                                if isinstance(c_val, str) and c_val:
                                    full_content_parts.append(c_val)
                                    pending_content_parts.append(c_val)
                                r_val = delta_obj.get("reasoning_content")
                                if isinstance(r_val, str) and r_val:
                                    full_reasoning_parts.append(r_val)
                                    pending_reasoning_parts.append(r_val)
                                tc_list = delta_obj.get("tool_calls")
                                if isinstance(tc_list, list):
                                    for tc in tc_list:
                                        if not isinstance(tc, dict):
                                            continue
                                        raw_idx = tc.get("index")
                                        if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                                            tc_idx = raw_idx
                                        else:
                                            tc_idx = len(tool_calls_map)
                                        entry = tool_calls_map.setdefault(
                                            tc_idx,
                                            {
                                                "id": "",
                                                "type": "function",
                                                "function": {"name": "", "arguments": ""},
                                            },
                                        )
                                        if isinstance(tc.get("id"), str) and tc["id"]:
                                            entry["id"] = tc["id"]
                                        if isinstance(tc.get("type"), str) and tc["type"]:
                                            entry["type"] = tc["type"]
                                        fn = tc.get("function")
                                        if isinstance(fn, dict):
                                            if isinstance(fn.get("name"), str) and fn["name"]:
                                                entry["function"]["name"] += fn["name"]
                                            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                                entry["function"]["arguments"] += fn["arguments"]

                    if _flush_progress(force=False):
                        break
        except urllib.error.HTTPError as exc:
            try:
                status = int(exc.code)
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    err_body = ""
                err_body = mask_secret(err_body, self.cfg.api_key)[:300]
            finally:
                exc.close()
            msg = f"HTTP {status} from {mask_secret(url, self.cfg.api_key)}: {err_body}"
            if self._is_overflow_error_text(msg):
                raise PromptOverflowError(msg) from None
            raise BackendError(msg) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError(
                f"Network error calling {mask_secret(url, self.cfg.api_key)}: "
                f"{mask_secret(str(exc), self.cfg.api_key)}"
            ) from None

        if not cancelled:
            _flush_progress(force=True)

        full_content = "".join(full_content_parts)
        full_reasoning = "".join(full_reasoning_parts)

        if cancelled:
            return ChatCompletionResult(
                message={"role": "assistant", "content": full_content},
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cancelled=True,
                progress_posts=progress_posts,
            )

        if prompt_tokens is not None and prompt_tokens > self.cfg.max_context_length:
            raise PromptOverflowError(
                f"Prompt tokens ({prompt_tokens}) exceeded max_context_length "
                f"({self.cfg.max_context_length})"
            )

        message_obj: dict[str, Any] = {
            "role": "assistant",
            "content": full_content,
        }
        if full_reasoning:
            message_obj["reasoning_content"] = full_reasoning
        if tool_calls_map:
            message_obj["tool_calls"] = [
                tool_calls_map[k] for k in sorted(tool_calls_map)
            ]

        if finish_reason_raw in VALID_CHAT_FINISH_REASONS:
            finish_reason = finish_reason_raw
        elif message_obj.get("tool_calls"):
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop"

        return ChatCompletionResult(
            message=message_obj,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cancelled=False,
            progress_posts=progress_posts,
        )

    def generate_chat_completion(
        self, req_payload: dict[str, Any]
    ) -> ChatCompletionResult:
        url = f"{self.cfg.backend_url.rstrip('/')}/v1/chat/completions"
        try:
            _, body = http_json_request(
                url,
                method="POST",
                payload=req_payload,
                timeout=self.cfg.request_timeout,
                secret_to_mask=self.cfg.api_key,
            )
        except Exception as exc:
            if self._is_overflow_error_text(str(exc)):
                raise PromptOverflowError(str(exc)) from exc
            raise BackendError(str(exc)) from exc

        choices = body.get("choices") if isinstance(body, dict) else None
        if not isinstance(choices, list) or not choices:
            raise BackendError("Backend /v1/chat/completions returned empty choices")
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise BackendError("Backend /v1/chat/completions choice missing 'message'")

        raw_msg = first["message"]
        role = str(raw_msg.get("role") or "assistant")
        raw_content = raw_msg.get("content")
        message_obj: dict[str, Any] = {
            "role": role,
            "content": "" if raw_content is None else str(raw_content),
        }
        if isinstance(raw_msg.get("reasoning_content"), str) and raw_msg["reasoning_content"]:
            message_obj["reasoning_content"] = raw_msg["reasoning_content"]
        if isinstance(raw_msg.get("tool_calls"), list) and raw_msg["tool_calls"]:
            message_obj["tool_calls"] = raw_msg["tool_calls"]

        raw_finish = str(first.get("finish_reason") or "").strip().lower()
        if raw_finish in VALID_CHAT_FINISH_REASONS:
            finish_reason = raw_finish
        elif message_obj.get("tool_calls"):
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop"

        usage = body.get("usage") if isinstance(body, dict) else None
        prompt_tokens = (
            _parse_optional_token_count(usage.get("prompt_tokens"))
            if isinstance(usage, dict)
            else None
        )
        completion_tokens = (
            _parse_optional_token_count(usage.get("completion_tokens"))
            if isinstance(usage, dict)
            else None
        )
        if prompt_tokens is not None and prompt_tokens > self.cfg.max_context_length:
            raise PromptOverflowError(
                f"Prompt tokens ({prompt_tokens}) exceeded max_context_length "
                f"({self.cfg.max_context_length})"
            )

        return ChatCompletionResult(
            message=message_obj,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def submit_chat_result(
        self,
        job_id: str,
        model_id: str,
        message: dict[str, Any] | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        state: str = "ok",
        fault_reason: str | None = None,
    ) -> None:
        url = f"{self.cfg.horde_url.rstrip('/')}/api/v2/generate/text/submit"
        if state == "ok":
            payload: dict[str, Any] = {
                "id": job_id,
                "message": message if message is not None else {"role": "assistant", "content": ""},
                "finish_reason": finish_reason,
                "model_id": model_id,
                "state": "ok",
            }
            if prompt_tokens is not None:
                payload["prompt_tokens"] = prompt_tokens
            if completion_tokens is not None:
                payload["completion_tokens"] = completion_tokens
        else:
            payload = {
                "id": job_id,
                "state": state,
                "model_id": model_id,
            }
            if fault_reason:
                payload["fault_reason"] = fault_reason
        http_json_request(
            url,
            method="POST",
            payload=payload,
            headers=self._horde_headers,
            timeout=30.0,
            secret_to_mask=self.cfg.api_key,
        )

    def _submit_chat_with_retry(
        self,
        job_id: str,
        model_id: str,
        message: dict[str, Any] | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        state: str = "ok",
        fault_reason: str | None = None,
        max_attempts: int = DEFAULT_SUBMIT_RETRIES,
    ) -> bool:
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                self.submit_chat_result(
                    job_id,
                    model_id=model_id,
                    message=message,
                    finish_reason=finish_reason,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    state=state,
                    fault_reason=fault_reason,
                )
                return True
            except FatalAuthError as exc:
                with self._stats_lock:
                    if self._fatal_auth_error is None:
                        self._fatal_auth_error = exc
                self.request_stop()
                self.log.error(
                    "Fatal AI Horde auth error on chat /submit for job %s: %s",
                    job_id,
                    exc,
                )
                return False
            except RetryableHttpError as exc:
                if attempt < max_attempts:
                    delay = compute_backoff_seconds(
                        attempt,
                        base=0.5,
                        cap=MAX_BACKOFF_SECONDS,
                        retry_after=exc.retry_after,
                    )
                    self.log.warning(
                        "Transient error on chat /submit (%s) for job %s "
                        "(attempt %d/%d); retrying in %.2fs: %s",
                        state,
                        job_id,
                        attempt,
                        max_attempts,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                self.log.error(
                    "Failed to submit chat (%s) for job %s after %d attempts: %s",
                    state,
                    job_id,
                    max_attempts,
                    exc,
                )
                return False
            except Exception as exc:
                self.log.error(
                    "Non-retryable error on chat /submit (%s) for job %s: %s",
                    state,
                    job_id,
                    mask_secret(str(exc), self.cfg.api_key),
                )
                return False
        return False

    def submit_result(
        self,
        job_id: str,
        generation: str,
        seed: int | None = None,
        state: str = "ok",
    ) -> None:
        url = f"{self.cfg.horde_url.rstrip('/')}/api/v2/generate/text/submit"
        payload: dict[str, Any] = {
            "id": job_id,
            "generation": generation,
            "state": state,
        }
        if state == "ok" and seed is not None:
            payload["seed"] = str(seed)
        http_json_request(
            url,
            method="POST",
            payload=payload,
            headers=self._horde_headers,
            timeout=30.0,
            secret_to_mask=self.cfg.api_key,
        )

    def _submit_with_retry(
        self,
        job_id: str,
        generation: str,
        seed: int | None = None,
        state: str = "ok",
        max_attempts: int = DEFAULT_SUBMIT_RETRIES,
    ) -> bool:
        for attempt in range(1, max(1, max_attempts) + 1):
            try:
                self.submit_result(job_id, generation, seed=seed, state=state)
                return True
            except FatalAuthError as exc:
                with self._stats_lock:
                    if self._fatal_auth_error is None:
                        self._fatal_auth_error = exc
                self.request_stop()
                self.log.error(
                    "Fatal AI Horde auth error on /submit for job %s: %s",
                    job_id,
                    exc,
                )
                return False
            except RetryableHttpError as exc:
                if attempt < max_attempts:
                    delay = compute_backoff_seconds(
                        attempt,
                        base=0.5,
                        cap=MAX_BACKOFF_SECONDS,
                        retry_after=exc.retry_after,
                    )
                    self.log.warning(
                        "Transient error on /submit (%s) for job %s "
                        "(attempt %d/%d); retrying in %.2fs: %s",
                        state,
                        job_id,
                        attempt,
                        max_attempts,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                self.log.error(
                    "Failed to submit (%s) for job %s after %d attempts: %s",
                    state,
                    job_id,
                    max_attempts,
                    exc,
                )
                return False
            except Exception as exc:
                self.log.error(
                    "Non-retryable error on /submit (%s) for job %s: %s",
                    state,
                    job_id,
                    mask_secret(str(exc), self.cfg.api_key),
                )
                return False
        return False

    def _process_chat_job(self, job: dict[str, Any], t0: float) -> None:
        job_id = str(job["id"])
        job_model_id = str(job.get("model") or self.cfg.horde_model)
        job_payload = job.get("payload") if isinstance(job.get("payload"), dict) else {}
        stream_progress = job_payload.get("stream_progress") is True

        try:
            chat_req, _seed = map_horde_chat_job_to_request(job, self.cfg)
            if stream_progress:
                chat_res = self.generate_chat_completion_stream(job_id, chat_req)
            else:
                chat_res = self.generate_chat_completion(chat_req)
        except PromptOverflowError as exc:
            self.log.warning(
                "Chat job %s refused due to prompt overflow (%s); reporting faulted",
                job_id,
                mask_secret(str(exc), self.cfg.api_key),
            )
            with self._stats_lock:
                self.faulted_jobs += 1
            self._submit_chat_with_retry(
                job_id,
                model_id=job_model_id,
                state="faulted",
                fault_reason="prompt_overflow",
                max_attempts=DEFAULT_FAULTED_SUBMIT_RETRIES,
            )
            return
        except Exception as exc:
            self.log.error(
                "Chat job %s inference failed (%s); reporting faulted",
                job_id,
                mask_secret(str(exc), self.cfg.api_key),
            )
            with self._stats_lock:
                self.faulted_jobs += 1
            self._submit_chat_with_retry(
                job_id,
                model_id=job_model_id,
                state="faulted",
                max_attempts=DEFAULT_FAULTED_SUBMIT_RETRIES,
            )
            return

        if chat_res.cancelled:
            self.log.info(
                "Chat job %s cancelled by AI Horde (progress=%d, %.2fs); skipping /submit",
                job_id,
                chat_res.progress_posts,
                time.monotonic() - t0,
            )
            return

        if self._submit_chat_with_retry(
            job_id,
            model_id=job_model_id,
            message=chat_res.message,
            finish_reason=chat_res.finish_reason,
            prompt_tokens=chat_res.prompt_tokens,
            completion_tokens=chat_res.completion_tokens,
            state="ok",
            max_attempts=DEFAULT_SUBMIT_RETRIES,
        ):
            with self._stats_lock:
                self.completed_jobs += 1
            elapsed = time.monotonic() - t0
            p_toks = chat_res.prompt_tokens
            g_toks = chat_res.completion_tokens
            chars = len(chat_res.message.get("content") or "")
            prog_suffix = (
                f", progress={chat_res.progress_posts}"
                if chat_res.progress_posts > 0
                else ""
            )
            if p_toks is not None and g_toks is not None:
                tok_s = g_toks / elapsed if elapsed > 0 else 0.0
                self.log.info(
                    "Submitted chat job %s (prompt=%dt, gen=%dt, finish=%s, chars=%d%s, %.2fs, %.1f tok/s)",
                    job_id,
                    p_toks,
                    g_toks,
                    chat_res.finish_reason,
                    chars,
                    prog_suffix,
                    elapsed,
                    tok_s,
                )
            elif g_toks is not None:
                tok_s = g_toks / elapsed if elapsed > 0 else 0.0
                self.log.info(
                    "Submitted chat job %s (gen=%dt, finish=%s, chars=%d%s, %.2fs, %.1f tok/s)",
                    job_id,
                    g_toks,
                    chat_res.finish_reason,
                    chars,
                    prog_suffix,
                    elapsed,
                    tok_s,
                )
            else:
                self.log.info(
                    "Submitted chat job %s (finish=%s, chars=%d%s, %.2fs)",
                    job_id,
                    chat_res.finish_reason,
                    chars,
                    prog_suffix,
                    elapsed,
                )

    def _process_job(self, job: dict[str, Any]) -> None:
        job_id = str(job["id"])
        job_payload = job.get("payload")
        if not isinstance(job_payload, dict):
            job_payload = {}

        t0 = time.monotonic()
        try:
            if job.get("chat") is True:
                self._process_chat_job(job, t0)
                return
            # Phase 1: local inference (on failure -> report faulted)
            try:
                comp_res, seed = self._infer_prompt_with_truncation(
                    job_id, job_payload
                )
                text = comp_res.text
            except Exception as exc:
                self.log.error(
                    "Job %s inference failed (%s); reporting faulted",
                    job_id,
                    mask_secret(str(exc), self.cfg.api_key),
                )
                with self._stats_lock:
                    self.faulted_jobs += 1
                self._submit_with_retry(
                    job_id,
                    "",
                    state="faulted",
                    max_attempts=DEFAULT_FAULTED_SUBMIT_RETRIES,
                )
                return

            # Phase 2: submit successful generation (retry transient errors; never faulted)
            if self._submit_with_retry(
                job_id,
                text,
                seed=seed,
                state="ok",
                max_attempts=DEFAULT_SUBMIT_RETRIES,
            ):
                with self._stats_lock:
                    self.completed_jobs += 1
                elapsed = time.monotonic() - t0
                p_toks = comp_res.prompt_tokens
                g_toks = comp_res.completion_tokens
                if p_toks is not None and g_toks is not None:
                    tok_s = g_toks / elapsed if elapsed > 0 else 0.0
                    self.log.info(
                        "Submitted job %s (prompt=%dt, gen=%dt, chars=%d, %.2fs, %.1f tok/s)",
                        job_id,
                        p_toks,
                        g_toks,
                        len(text),
                        elapsed,
                        tok_s,
                    )
                elif g_toks is not None:
                    tok_s = g_toks / elapsed if elapsed > 0 else 0.0
                    self.log.info(
                        "Submitted job %s (gen=%dt, chars=%d, %.2fs, %.1f tok/s)",
                        job_id,
                        g_toks,
                        len(text),
                        elapsed,
                        tok_s,
                    )
                elif p_toks is not None:
                    self.log.info(
                        "Submitted job %s (prompt=%dt, chars=%d, %.2fs)",
                        job_id,
                        p_toks,
                        len(text),
                        elapsed,
                    )
                else:
                    self.log.info(
                        "Submitted job %s (chars=%d, %.2fs)",
                        job_id,
                        len(text),
                        elapsed,
                    )
        finally:
            self._slot_sem.release()

    def run(self, once: bool = False) -> int:
        prev_sigint = None
        prev_sigterm = None
        in_main = threading.current_thread() is threading.main_thread()
        if in_main:
            def _handle_sig(signum: int, _frame: Any) -> None:
                self._stop_signal = signum
                self.request_stop()

            prev_sigint = signal.signal(signal.SIGINT, _handle_sig)
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sig)

        failures = 0
        maint_hits = 0
        exit_code = 0
        futures: set[Future[None]] = set()
        executor = ThreadPoolExecutor(
            max_workers=self.cfg.threads,
            thread_name_prefix="horde-job",
        )
        try:
            while not self._stop_event.is_set():
                if not self._slot_sem.acquire(timeout=0.2):
                    continue

                try:
                    job = self.pop_job()
                except WorkerMaintenanceError as exc:
                    self._slot_sem.release()
                    maint_hits += 1
                    self.log.warning(
                        "Worker '%s' is in maintenance mode (auto_triggered=%s, hit=%d): %s",
                        self.cfg.worker_name,
                        exc.auto_triggered,
                        maint_hits,
                        mask_secret(str(exc), self.cfg.api_key),
                    )
                    if once:
                        exit_code = 0
                        break
                    delay = min(
                        MAINTENANCE_BACKOFF_MAX,
                        MAINTENANCE_BACKOFF_BASE * (2 ** min(maint_hits - 1, 3)),
                    )
                    self.log.warning(
                        "Backing off %.1fs while worker '%s' is in maintenance mode",
                        delay,
                        self.cfg.worker_name,
                    )
                    self._stop_event.wait(delay)
                    if not self._stop_event.is_set() and exc.auto_triggered:
                        self._try_clear_auto_maintenance()
                    continue
                except FatalAuthError as exc:
                    self._slot_sem.release()
                    self.log.error("Fatal AI Horde auth error: %s", exc)
                    exit_code = 2
                    break
                except RetryableHttpError as exc:
                    self._slot_sem.release()
                    failures += 1
                    delay = compute_backoff_seconds(
                        failures,
                        base=max(0.5, self.cfg.poll_interval),
                        cap=MAX_BACKOFF_SECONDS,
                        retry_after=exc.retry_after,
                    )
                    self.log.warning(
                        "Transient error on /pop (%s); backing off %.2fs",
                        exc,
                        delay,
                    )
                    self._stop_event.wait(delay)
                    continue
                except Exception as exc:
                    self._slot_sem.release()
                    failures += 1
                    delay = compute_backoff_seconds(
                        failures,
                        base=max(0.5, self.cfg.poll_interval),
                        cap=MAX_BACKOFF_SECONDS,
                    )
                    self.log.warning(
                        "Unexpected error on /pop (%s); backing off %.2fs",
                        mask_secret(str(exc), self.cfg.api_key),
                        delay,
                    )
                    self._stop_event.wait(delay)
                    continue

                failures = 0
                maint_hits = 0
                if job is None:
                    self._slot_sem.release()
                    if once:
                        break
                    self._stop_event.wait(self.cfg.poll_interval)
                    continue

                fut = executor.submit(self._process_job, job)
                futures.add(fut)
                futures = {f for f in futures if not f.done()}

                if once:
                    break

            if self._stop_signal is not None:
                self.log.info(
                    "Received signal %d; draining in-flight jobs...",
                    self._stop_signal,
                )
        finally:
            executor.shutdown(wait=True)
            if in_main:
                if prev_sigint is not None:
                    signal.signal(signal.SIGINT, prev_sigint)
                if prev_sigterm is not None:
                    signal.signal(signal.SIGTERM, prev_sigterm)

        if self._fatal_auth_error is not None:
            exit_code = 2
        return exit_code


def _parse_env_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def _parse_priority_usernames(raw: list[str] | None) -> list[str]:
    if not raw:
        return []
    result: list[str] = []
    for item in raw:
        for part in item.split(","):
            name = part.strip()
            if name:
                result.append(name)
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AI Horde Text Worker v2 for llm-asm --serve"
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("LLM_ASM_BACKEND_URL", DEFAULT_BACKEND_URL),
        help=f"llm-asm --serve base URL (default: {DEFAULT_BACKEND_URL})",
    )
    parser.add_argument(
        "--horde-url",
        default=os.environ.get("HORDE_URL", DEFAULT_HORDE_URL),
        help=f"AI Horde API base URL (default: {DEFAULT_HORDE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("HORDE_API_KEY", ""),
        help="AI Horde API key (or set HORDE_API_KEY env var)",
    )
    parser.add_argument(
        "--worker-name",
        default=os.environ.get("HORDE_WORKER_NAME"),
        help="Worker display name on AI Horde",
    )
    parser.add_argument(
        "--horde-model",
        "--model-name",
        dest="horde_model",
        default=os.environ.get("HORDE_MODEL"),
        help="Model name advertised to AI Horde (alias: --model-name; default: auto from /health)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help=f"Maximum generation tokens per job (default: {DEFAULT_MAX_LENGTH})",
    )
    parser.add_argument(
        "--max-context-length",
        type=int,
        default=None,
        help="Maximum context length advertised (default: auto from /health max_seq)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Concurrent job slots (default: auto from /health max_slots)",
    )
    parser.add_argument(
        "--nsfw",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow NSFW prompts (default: --no-nsfw)",
    )
    parser.add_argument(
        "--prompt-format",
        choices=("auto-chatml", "raw"),
        default=os.environ.get("PROMPT_FORMAT", DEFAULT_PROMPT_FORMAT),
        help=f"Prompt adaptation mode (default: {DEFAULT_PROMPT_FORMAT})",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable <think> reasoning block in auto-chatml mode (default: --no-thinking)",
    )
    parser.add_argument(
        "--chat-jobs",
        action=argparse.BooleanOptionalAction,
        default=_parse_env_bool("CHAT_JOBS", True),
        help="Accept AI Horde Chat jobs via /v1/chat/completions (default: --chat-jobs, env: CHAT_JOBS)",
    )
    parser.add_argument(
        "--prompt-jobs",
        action=argparse.BooleanOptionalAction,
        default=_parse_env_bool("PROMPT_JOBS", True),
        help="Accept legacy text prompt jobs via /v1/completions (default: --prompt-jobs, env: PROMPT_JOBS)",
    )
    parser.add_argument(
        "--priority-usernames",
        nargs="*",
        default=None,
        help="Priority AI Horde usernames (space or comma separated)",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL,
        help=f"Seconds between empty /pop polls (default: {DEFAULT_POLL_INTERVAL})",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=DEFAULT_REQUEST_TIMEOUT,
        help=f"Backend /v1/completions timeout in seconds (default: {DEFAULT_REQUEST_TIMEOUT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate backend /health and print resolved config without polling AI Horde",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single /pop cycle and exit (useful for smoke tests)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser


def resolve_config(
    args: argparse.Namespace, health: BackendHealth
) -> WorkerConfig:
    horde_model = args.horde_model or health.model
    max_context = (
        int(args.max_context_length)
        if args.max_context_length is not None
        else health.max_seq
    )
    threads = (
        int(args.threads) if args.threads is not None else health.max_slots
    )
    worker_name = args.worker_name or f"llm-asm-{socket.gethostname()}"

    chat_jobs = bool(getattr(args, "chat_jobs", True))
    prompt_jobs = bool(getattr(args, "prompt_jobs", True))
    if not chat_jobs and not prompt_jobs:
        raise ValueError("Cannot disable both --chat-jobs and --prompt-jobs")
    if chat_jobs and ":" in horde_model:
        raise ValueError(
            f"Invalid --horde-model '{horde_model}': ':' is not allowed when --chat-jobs is enabled"
        )

    return WorkerConfig(
        backend_url=args.backend_url.rstrip("/"),
        horde_url=args.horde_url.rstrip("/"),
        api_key=args.api_key or "",
        worker_name=worker_name,
        horde_model=horde_model,
        max_length=max(1, int(args.max_length)),
        max_context_length=max(64, max_context),
        threads=max(1, threads),
        nsfw=bool(args.nsfw),
        priority_usernames=_parse_priority_usernames(args.priority_usernames),
        poll_interval=max(0.05, float(args.poll_interval)),
        request_timeout=max(1.0, float(args.request_timeout)),
        prompt_format=str(args.prompt_format),
        enable_thinking=bool(args.thinking),
        chat_jobs=chat_jobs,
        prompt_jobs=prompt_jobs,
    )


def configure_logging(secret: str, verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("horde_worker")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    fmt = ApiKeyMaskFormatter("%(asctime)s [%(levelname)s] %(message)s", secret=secret)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    else:
        for handler in logger.handlers:
            handler.setFormatter(fmt)
    for flt in list(logger.filters):
        if isinstance(flt, ApiKeyMaskFilter):
            logger.removeFilter(flt)
    mask_filter = ApiKeyMaskFilter(secret)
    logger.addFilter(mask_filter)
    for handler in logger.handlers:
        for flt in list(handler.filters):
            if isinstance(flt, ApiKeyMaskFilter):
                handler.removeFilter(flt)
        handler.addFilter(mask_filter)
    return logger


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logger = configure_logging(args.api_key or "", verbose=args.verbose)

    if not args.chat_jobs and not args.prompt_jobs:
        parser.error("Cannot disable both --chat-jobs and --prompt-jobs")

    try:
        health = fetch_backend_health(args.backend_url)
    except BackendError as exc:
        logger.error("%s", exc)
        return 1

    try:
        cfg = resolve_config(args, health)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    if args.check:
        print(json.dumps(cfg.safe_summary(), indent=2))
        return 0

    if not cfg.api_key:
        logger.error("Missing AI Horde API key: pass --api-key or set HORDE_API_KEY")
        return 2

    logger.info(
        "Starting AI Horde worker '%s' model='%s' ctx=%d max_len=%d threads=%d",
        cfg.worker_name,
        cfg.horde_model,
        cfg.max_context_length,
        cfg.max_length,
        cfg.threads,
    )
    worker = HordeWorker(cfg, logger=logger)
    return worker.run(once=args.once)


if __name__ == "__main__":
    sys.exit(main())
