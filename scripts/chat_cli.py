#!/usr/bin/env python3
"""Interactive multi-model CLI chat backed by ./build/llm-asm (--serve).

Features:
- Auto-discovers native model weights in models/*/
- Manages an ephemeral local ./build/llm-asm --serve <port> --conc 1 --ctx <ctx>
- Hot-swaps models on Tab / Shift+Tab while preserving conversation history
- Streams SSE tokens (content + dim reasoning_content) with exact prefill/decode/TTFT/ctx metrics
- Pure stdlib + rich (with graceful plain-text fallback when non-TTY)
"""

from __future__ import annotations

import argparse
import atexit
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import time
import tty
from typing import Any, Optional
from urllib.parse import urlparse

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    HAS_RICH = True
except ImportError:
    HAS_RICH = False

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "build" / "llm-asm"
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_MAX_TOKENS = 1024

MODEL_EXTENSIONS = (".g4bin", ".mc5bin", ".ik2bin", ".lfm3bin", ".asmbin")
MODEL_ORDER = (
    "gemma4",
    "lfm3",
    "qwen3",
    "minicpm5",
    "inkling2",
)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path
    size_bytes: int
    ext: str
    default_ctx: int

    @property
    def size_human(self) -> str:
        gb = self.size_bytes / (1024**3)
        if gb >= 1.0:
            return f"{gb:.2f} GiB"
        mb = self.size_bytes / (1024**2)
        return f"{mb:.0f} MiB"


def default_ctx_for_model(name: str, ext: str) -> int:
    """Default 65536 (64k) for all models except Qwen3 (16384 due to FP32 KV cache)."""
    low = name.lower()
    if "qwen3" in low or ext.lower() == ".asmbin":
        return 16384
    return 65536


def _model_sort_key(spec: ModelSpec) -> tuple[int, str]:
    low = spec.name.lower()
    for idx, prefix in enumerate(MODEL_ORDER):
        if prefix in low:
            return (idx, low)
    return (len(MODEL_ORDER), low)


def discover_models(models_dir: Path = DEFAULT_MODELS_DIR) -> list[ModelSpec]:
    """Scan models/*/ for native weight files in clean canonical order."""
    if not models_dir.is_dir():
        return []
    found: list[ModelSpec] = []
    for entry in sorted(models_dir.iterdir()):
        if not entry.is_dir():
            continue
        candidates = [
            f
            for f in sorted(entry.iterdir())
            if f.is_file() and f.suffix.lower() in MODEL_EXTENSIONS
        ]
        for weight_file in candidates:
            name = entry.name if len(candidates) == 1 else f"{entry.name}/{weight_file.stem}"
            ext = weight_file.suffix.lower()
            found.append(
                ModelSpec(
                    name=name,
                    path=weight_file.resolve(),
                    size_bytes=weight_file.stat().st_size,
                    ext=ext,
                    default_ctx=default_ctx_for_model(name, ext),
                )
            )
    found.sort(key=_model_sort_key)
    return found


def resolve_model(models: list[ModelSpec], query: str) -> Optional[ModelSpec]:
    """Resolve model by 1-based index, exact name, prefix/substring, or filesystem path."""
    q = query.strip()
    if not q:
        return None
    if q.isdigit():
        idx = int(q) - 1
        if 0 <= idx < len(models):
            return models[idx]
    q_low = q.lower()
    for m in models:
        if m.name.lower() == q_low:
            return m
    for m in models:
        if m.name.lower().startswith(q_low):
            return m
    for m in models:
        if q_low in m.name.lower() or q_low in m.path.name.lower():
            return m
    p = Path(q).expanduser()
    if p.is_file():
        rp = p.resolve()
        ext = rp.suffix.lower()
        name = rp.parent.name if rp.parent.name not in ("", "models") else rp.stem
        return ModelSpec(
            name=name,
            path=rp,
            size_bytes=rp.stat().st_size,
            ext=ext,
            default_ctx=default_ctx_for_model(name, ext),
        )
    return None


def find_free_port(host: str = "127.0.0.1") -> int:
    """Bind to port 0 on loopback to obtain an ephemeral unused TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def parse_sse_line(raw_line: str) -> Any:
    """Parse a single SSE line.

    Returns:
      - "[DONE]" on `data: [DONE]`
      - parsed JSON dict on `data: {...}`
      - None on comments, blank lines, or malformed/non-data lines
    """
    line = raw_line.strip()
    if not line or line.startswith(":"):
        return None
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload:
        return None
    if payload == "[DONE]":
        return "[DONE]"
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


def compute_metrics(
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
    ttft_s: float,
    total_s: float,
    decode_s: float,
    max_ctx: int,
) -> dict[str, Any]:
    """Compute exact prefill, decode, TTFT, cache hit, and context occupancy metrics."""
    prompt_tokens = max(0, int(prompt_tokens))
    cached_tokens = max(0, min(prompt_tokens, int(cached_tokens)))
    completion_tokens = max(0, int(completion_tokens))
    uncached = max(0, prompt_tokens - cached_tokens)
    fully_cached = prompt_tokens > 0 and uncached == 0

    prefill_tok_s = (uncached / ttft_s) if (uncached > 0 and ttft_s > 0.0) else 0.0

    # decode_s = t_end - t_first_tok measures (N - 1) inter-token intervals
    if completion_tokens > 1 and decode_s > 0.0:
        eff_decode_s = decode_s
        decode_tok_s = (completion_tokens - 1) / decode_s
    else:
        eff_decode_s = total_s
        decode_tok_s = (
            (completion_tokens / total_s)
            if (completion_tokens > 0 and total_s > 0.0)
            else 0.0
        )

    total_tokens = prompt_tokens + completion_tokens
    ctx_pct = (100.0 * total_tokens / max_ctx) if max_ctx > 0 else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "uncached_prompt_tokens": uncached,
        "fully_cached": fully_cached,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "max_ctx": max_ctx,
        "ctx_pct": ctx_pct,
        "ttft_s": ttft_s,
        "decode_s": eff_decode_s,
        "total_s": total_s,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
    }


def format_metrics_line(m: dict[str, Any]) -> str:
    """Format a compact, scannable metrics summary line."""
    if m["fully_cached"]:
        prefill_str = f"prefill: 100% cached ({m['cached_tokens']} tok)"
    elif m["prompt_tokens"] > 0:
        prefill_str = f"prefill: {m['prefill_tok_s']:.1f} tok/s"
        if m["cached_tokens"] > 0:
            prefill_str += f" (cached: {m['cached_tokens']} tok)"
    else:
        prefill_str = "prefill: n/a"

    decode_str = (
        f"decode: {m['decode_tok_s']:.1f} tok/s ({m['completion_tokens']} tok)"
        if m["completion_tokens"] > 0
        else "decode: 0 tok"
    )

    ttft_s = m["ttft_s"]
    ttft_str = f"ttft: {ttft_s * 1000.0:.0f} ms" if ttft_s < 1.0 else f"ttft: {ttft_s:.2f} s"

    if m["max_ctx"] > 0:
        ctx_str = f"ctx: {m['total_tokens']}/{m['max_ctx']} ({m['ctx_pct']:.1f}%)"
    else:
        ctx_str = f"ctx: {m['total_tokens']} tok"

    return f"{prefill_str}  |  {decode_str}  |  {ttft_str}  |  {ctx_str}"


class BackendManager:
    """Manages an ephemeral ./build/llm-asm --serve child process or a remote URL."""

    def __init__(
        self,
        binary: Path = DEFAULT_BINARY,
        remote_url: Optional[str] = None,
        console: Optional[Any] = None,
    ) -> None:
        self.binary = binary
        self.remote_url = remote_url.rstrip("/") if remote_url else None
        self.console = console
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._stderr_file: Optional[Any] = None
        self.port: Optional[int] = None
        self.base_url: Optional[str] = self.remote_url
        self.active_model: Optional[ModelSpec] = None
        self.active_model_name: str = ""
        self.active_ctx: int = 0
        atexit.register(self.stop)

    @property
    def is_remote(self) -> bool:
        return self.remote_url is not None

    def _http_get_json(self, url: str, timeout: float = 2.0) -> Optional[dict[str, Any]]:
        parsed = urlparse(url)
        conn_cls = (
            http.client.HTTPSConnection
            if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        conn = conn_cls(host, port, timeout=timeout)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status == 200:
                return json.loads(body.decode("utf-8", errors="replace"))
        except Exception:
            return None
        finally:
            conn.close()
        return None

    def connect_remote(self, ctx_override: Optional[int] = None) -> None:
        assert self.remote_url is not None
        health = self._http_get_json(f"{self.remote_url}/health", timeout=5.0)
        if not health:
            health = self._http_get_json(f"{self.remote_url}/v1/health", timeout=5.0)
        if not health:
            raise RuntimeError(f"Could not connect to {self.remote_url}/health")
        self.active_model_name = str(health.get("model", "remote-model"))
        self.active_ctx = int(ctx_override or health.get("max_seq", 65536))
        self.base_url = self.remote_url

    def _read_stderr_tail(self, max_bytes: int = 2048) -> str:
        if self._stderr_file is None:
            return ""
        try:
            self._stderr_file.flush()
            self._stderr_file.seek(0, os.SEEK_END)
            size = self._stderr_file.tell()
            self._stderr_file.seek(max(0, size - max_bytes))
            data = self._stderr_file.read()
            return data.decode("utf-8", errors="replace").strip()
        except Exception:
            return ""

    def stop(self) -> None:
        """Terminate child ./build/llm-asm process cleanly and wait for VRAM release."""
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=3.0)
            except Exception:
                pass
            time.sleep(0.15)
        if self._stderr_file is not None:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            self._stderr_file = None
        if not self.is_remote:
            self.port = None
            self.base_url = None
            self.active_model = None
            self.active_model_name = ""
            self.active_ctx = 0

    def start(self, model: ModelSpec, ctx: Optional[int] = None, timeout_s: float = 180.0) -> None:
        """Stop any previous backend and start ./build/llm-asm for `model`."""
        if self.is_remote:
            self.connect_remote(ctx_override=ctx)
            return

        if not self.binary.is_file():
            raise RuntimeError(f"Binary not found: {self.binary} (run 'make' first)")

        self.stop()

        target_ctx = int(ctx) if ctx is not None else model.default_ctx
        port = find_free_port("127.0.0.1")
        cmd = [
            str(self.binary),
            "-m",
            str(model.path),
            "--serve",
            str(port),
            "--conc",
            "1",
            "--ctx",
            str(target_ctx),
        ]

        self._stderr_file = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
            start_new_session=True,
        )
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}"

        health_url = f"{self.base_url}/health"
        msg = f"Loading {model.name} ({model.size_human}, ctx={target_ctx}) on 127.0.0.1:{port}..."
        t0 = time.monotonic()

        def _wait_loop() -> dict[str, Any]:
            while True:
                if self.proc is not None and self.proc.poll() is not None:
                    rc = self.proc.returncode
                    err = self._read_stderr_tail()
                    self.stop()
                    raise RuntimeError(
                        f"llm-asm exited with code {rc} while loading {model.name}.\n{err}".strip()
                    )
                health = self._http_get_json(health_url, timeout=1.0)
                if health and health.get("status") == "ok":
                    return health
                if time.monotonic() - t0 > timeout_s:
                    err = self._read_stderr_tail()
                    self.stop()
                    raise RuntimeError(
                        f"Timed out ({timeout_s:.0f}s) waiting for /health from {model.name}.\n{err}".strip()
                    )
                time.sleep(0.15)

        if HAS_RICH and self.console is not None and sys.stdout.isatty():
            with self.console.status(f"[cyan]{msg}[/cyan]", spinner="dots"):
                health = _wait_loop()
        else:
            print(msg, flush=True)
            health = _wait_loop()

        self.active_model = model
        self.active_model_name = model.name
        reported_ctx = health.get("max_seq")
        self.active_ctx = (
            reported_ctx
            if isinstance(reported_ctx, int) and reported_ctx > 0
            else target_ctx
        )


@dataclass(frozen=True)
class InputEvent:
    kind: str  # "submit", "next_model", "prev_model", "eof", "interrupt"
    text: str = ""


class RawLineEditor:
    """Minimal raw-mode UTF-8 line editor with Tab / Shift+Tab hot-swap support."""

    def __init__(self) -> None:
        self.history: list[str] = []

    def read_line(self, prompt_plain: str, prompt_ansi: str) -> InputEvent:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            try:
                line = input(prompt_plain)
                return InputEvent("submit", line)
            except EOFError:
                return InputEvent("eof")
            except KeyboardInterrupt:
                return InputEvent("interrupt")

        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        buf: list[str] = []
        cursor = 0
        hist_idx = len(self.history)
        saved_current = ""

        def redraw() -> None:
            text = "".join(buf)
            tail_len = len(buf) - cursor
            out = f"\r\x1b[2K{prompt_ansi}{text}"
            if tail_len > 0:
                out += f"\x1b[{tail_len}D"
            sys.stdout.write(out)
            sys.stdout.flush()

        def read_byte(timeout: Optional[float] = None) -> bytes:
            if timeout is not None:
                r, _, _ = select.select([fd], [], [], timeout)
                if not r:
                    return b""
            return os.read(fd, 1)

        def read_utf8_char(first: bytes) -> str:
            b0 = first[0]
            if b0 < 0x80:
                return first.decode("ascii", errors="ignore")
            if (b0 & 0xE0) == 0xC0:
                need = 1
            elif (b0 & 0xF0) == 0xE0:
                need = 2
            elif (b0 & 0xF8) == 0xF0:
                need = 3
            else:
                return ""
            raw = bytearray(first)
            for _ in range(need):
                nxt = read_byte(0.05)
                if not nxt:
                    break
                raw.extend(nxt)
            return raw.decode("utf-8", errors="ignore")

        try:
            tty.setraw(fd)
            redraw()
            while True:
                ch = read_byte()
                if not ch:
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    return InputEvent("eof")

                b = ch[0]
                if b in (13, 10):  # Enter
                    line = "".join(buf)
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    if line.strip() and (not self.history or self.history[-1] != line):
                        self.history.append(line)
                    return InputEvent("submit", line)

                if b == 9:  # Tab -> next model
                    sys.stdout.write("\r\x1b[2K")
                    sys.stdout.flush()
                    return InputEvent("next_model")

                if b == 3:  # Ctrl+C
                    sys.stdout.write("^C\r\n")
                    sys.stdout.flush()
                    return InputEvent("interrupt")

                if b == 4:  # Ctrl+D
                    if not buf:
                        sys.stdout.write("\r\n")
                        sys.stdout.flush()
                        return InputEvent("eof")
                    if cursor < len(buf):
                        del buf[cursor]
                        redraw()
                    continue

                if b in (127, 8):  # Backspace
                    if cursor > 0:
                        cursor -= 1
                        del buf[cursor]
                        redraw()
                    continue

                if b == 21:  # Ctrl+U
                    buf.clear()
                    cursor = 0
                    redraw()
                    continue

                if b == 11:  # Ctrl+K
                    del buf[cursor:]
                    redraw()
                    continue

                if b == 1:  # Ctrl+A (Home)
                    cursor = 0
                    redraw()
                    continue

                if b == 5:  # Ctrl+E (End)
                    cursor = len(buf)
                    redraw()
                    continue

                if b == 23:  # Ctrl+W (delete previous word)
                    while cursor > 0 and buf[cursor - 1] == " ":
                        cursor -= 1
                        del buf[cursor]
                    while cursor > 0 and buf[cursor - 1] != " ":
                        cursor -= 1
                        del buf[cursor]
                    redraw()
                    continue

                if b == 27:  # Escape sequence
                    nxt = read_byte(0.05)
                    if not nxt:
                        continue
                    if nxt == b"[":
                        seq = bytearray()
                        while True:
                            c2 = read_byte(0.05)
                            if not c2:
                                break
                            seq.extend(c2)
                            if 0x40 <= c2[0] <= 0x7E:
                                break
                        code = bytes(seq)
                        if code == b"Z":  # Shift+Tab -> prev model
                            sys.stdout.write("\r\x1b[2K")
                            sys.stdout.flush()
                            return InputEvent("prev_model")
                        elif code == b"D":  # Left
                            if cursor > 0:
                                cursor -= 1
                                redraw()
                        elif code == b"C":  # Right
                            if cursor < len(buf):
                                cursor += 1
                                redraw()
                        elif code == b"A":  # Up (history)
                            if self.history and hist_idx > 0:
                                if hist_idx == len(self.history):
                                    saved_current = "".join(buf)
                                hist_idx -= 1
                                buf = list(self.history[hist_idx])
                                cursor = len(buf)
                                redraw()
                        elif code == b"B":  # Down (history)
                            if hist_idx < len(self.history):
                                hist_idx += 1
                                if hist_idx == len(self.history):
                                    buf = list(saved_current)
                                else:
                                    buf = list(self.history[hist_idx])
                                cursor = len(buf)
                                redraw()
                        elif code in (b"H", b"1~", b"7~"):  # Home
                            cursor = 0
                            redraw()
                        elif code in (b"F", b"4~", b"8~"):  # End
                            cursor = len(buf)
                            redraw()
                        elif code == b"3~":  # Delete
                            if cursor < len(buf):
                                del buf[cursor]
                                redraw()
                    elif nxt == b"O":
                        c2 = read_byte(0.05)
                        if c2 == b"H":
                            cursor = 0
                            redraw()
                        elif c2 == b"F":
                            cursor = len(buf)
                            redraw()
                    continue

                if b >= 32:
                    decoded = read_utf8_char(ch)
                    if decoded:
                        for c_char in decoded:
                            buf.insert(cursor, c_char)
                            cursor += 1
                        redraw()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def stream_chat_completion(
    base_url: str,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    max_ctx: int,
) -> tuple[str, dict[str, Any], bool]:
    """Stream /v1/chat/completions over SSE and return (assistant_text, metrics, interrupted)."""
    parsed = urlparse(f"{base_url.rstrip('/')}/v1/chat/completions")
    conn_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"

    payload = json.dumps(
        {
            "model": model_name,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    conn = conn_cls(host, port, timeout=600)
    is_tty = sys.stdout.isatty()
    content_parts: list[str] = []
    streamed_chunks = 0
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    in_reasoning = False
    interrupted = False

    t_req = time.perf_counter()
    t_first_tok: Optional[float] = None

    try:
        conn.request(
            "POST",
            path,
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {resp.status}: {err_body.strip()}")

        while True:
            raw = resp.readline()
            if not raw:
                break
            evt = parse_sse_line(raw.decode("utf-8", errors="replace"))
            if evt is None:
                continue
            if evt == "[DONE]":
                break
            if not isinstance(evt, dict):
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                    cached_tokens = details["cached_tokens"]

            choices = evt.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            delta = choices[0].get("delta")
            if not isinstance(delta, dict):
                continue

            rc = delta.get("reasoning_content")
            if isinstance(rc, str) and rc:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                streamed_chunks += 1
                if not in_reasoning:
                    in_reasoning = True
                    if is_tty:
                        sys.stdout.write("\x1b[2m")
                sys.stdout.write(rc)
                sys.stdout.flush()

            piece = delta.get("content")
            if isinstance(piece, str) and piece:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                streamed_chunks += 1
                if in_reasoning:
                    in_reasoning = False
                    if is_tty:
                        sys.stdout.write("\x1b[0m\n")
                    else:
                        sys.stdout.write("\n")
                content_parts.append(piece)
                sys.stdout.write(piece)
                sys.stdout.flush()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if in_reasoning and is_tty:
            sys.stdout.write("\x1b[0m")
        sys.stdout.write("\n")
        sys.stdout.flush()
        conn.close()

    t_end = time.perf_counter()
    total_s = max(1e-6, t_end - t_req)
    ttft_s = max(1e-6, (t_first_tok - t_req) if t_first_tok is not None else total_s)
    decode_s = max(0.0, (t_end - t_first_tok) if t_first_tok is not None else 0.0)
    final_completion = completion_tokens if completion_tokens > 0 else streamed_chunks

    metrics = compute_metrics(
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=final_completion,
        ttft_s=ttft_s,
        total_s=total_s,
        decode_s=decode_s,
        max_ctx=max_ctx,
    )
    return "".join(content_parts), metrics, interrupted


def print_models_list(
    models: list[ModelSpec],
    active_name: Optional[str] = None,
    console: Optional[Any] = None,
) -> None:
    if not models:
        print(f"No native models found in {DEFAULT_MODELS_DIR}/")
        return
    if HAS_RICH and console is not None and sys.stdout.isatty():
        table = Table(title="Discovered models (models/*/)", show_header=True)
        table.add_column("#", justify="right", style="cyan")
        table.add_column("Model", style="bold")
        table.add_column("Size", justify="right")
        table.add_column("Default ctx", justify="right")
        table.add_column("Path", style="dim")
        for idx, m in enumerate(models, 1):
            marker = " *" if active_name and m.name == active_name else ""
            table.add_row(
                str(idx),
                f"{m.name}{marker}",
                m.size_human,
                str(m.default_ctx),
                str(m.path.relative_to(REPO_ROOT) if m.path.is_relative_to(REPO_ROOT) else m.path),
            )
        console.print(table)
    else:
        for idx, m in enumerate(models, 1):
            marker = " *" if active_name and m.name == active_name else ""
            rel = m.path.relative_to(REPO_ROOT) if m.path.is_relative_to(REPO_ROOT) else m.path
            print(f"{idx}. {m.name}{marker}  [{m.size_human}, ctx={m.default_ctx}]  {rel}")


def print_help(console: Optional[Any] = None) -> None:
    lines = [
        "Key bindings:",
        "  Tab / Shift+Tab   Switch to next / previous model (preserves history)",
        "  Ctrl+C            Clear current line or interrupt ongoing generation",
        "  Ctrl+D            Exit cleanly",
        "  Arrows / Home / End / Ctrl+U / Ctrl+K / Ctrl+W   Line editing & history",
        "",
        "Commands:",
        "  /model [name|N]   List models or switch directly",
        "  /ctx <N>          Change context limit and reload current model",
        "  /max <N>          Change max_tokens per reply (default 1024)",
        "  /system [text]    Show or update system prompt ('/system clear' to clear)",
        "  /clear            Reset conversation history",
        "  /help             Show this help",
        "  /exit, /quit      Exit",
    ]
    if HAS_RICH and console is not None and sys.stdout.isatty():
        console.print(Panel("\n".join(lines), title="llm-chat Help", border_style="cyan"))
    else:
        print("\n".join(lines))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-chat",
        description="Interactive multi-model CLI chat backed by ./build/llm-asm (--serve).",
    )
    p.add_argument("--list", action="store_true", help="List discovered models in models/*/ and exit.")
    p.add_argument("--model", "-m", default=None, help="Initial model (name, index, or path).")
    p.add_argument("--ctx", "-c", type=int, default=None, help="Context/KV cache size (default 65536; Qwen3 16384).")
    p.add_argument(
        "--max-tokens",
        "-n",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum tokens per reply (default {DEFAULT_MAX_TOKENS}).",
    )
    p.add_argument("--system", "-s", default=None, help="Initial system prompt.")
    p.add_argument("--url", default=None, help="Connect to an already running OpenAI-compatible server (no subprocess).")
    p.add_argument("--binary", default=str(DEFAULT_BINARY), help="Path to llm-asm binary (default ./build/llm-asm).")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    console = Console() if HAS_RICH else None
    models = discover_models(DEFAULT_MODELS_DIR)

    if args.list:
        print_models_list(models, console=console)
        return 0

    backend = BackendManager(
        binary=Path(args.binary).expanduser().resolve(),
        remote_url=args.url,
        console=console,
    )

    def _sigterm_handler(_signum: int, _frame: Any) -> None:
        backend.stop()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    current_idx = 0
    ctx_override: Optional[int] = args.ctx
    max_tokens = max(1, int(args.max_tokens))
    system_prompt: Optional[str] = args.system
    history: list[dict[str, str]] = []

    try:
        if backend.is_remote:
            backend.connect_remote(ctx_override=ctx_override)
        else:
            if not models and not args.model:
                print(f"Error: no models found in {DEFAULT_MODELS_DIR}/", file=sys.stderr)
                return 1
            if args.model:
                selected = resolve_model(models, args.model)
                if selected is None:
                    print(f"Error: model not found: {args.model}", file=sys.stderr)
                    return 1
                if selected in models:
                    current_idx = models.index(selected)
                else:
                    models.insert(0, selected)
                    current_idx = 0
            else:
                selected = models[0]
            backend.start(selected, ctx=ctx_override)
    except Exception as exc:
        print(f"Error starting backend: {exc}", file=sys.stderr)
        backend.stop()
        return 1

    header = (
        f"Active model: {backend.active_model_name}  |  ctx: {backend.active_ctx}  |  "
        f"max_tokens: {max_tokens}\n"
        f"Press Tab / Shift+Tab to switch models on the fly, /help for commands."
    )
    if HAS_RICH and console is not None and sys.stdout.isatty():
        console.print(Panel(header, title="llm-chat", border_style="green"))
    else:
        print(header)

    editor = RawLineEditor()

    def switch_to_index(new_idx: int) -> None:
        nonlocal current_idx
        if backend.is_remote:
            print("Remote --url mode active: model switching with Tab is disabled.")
            return
        if len(models) <= 1:
            print("Only one model is available.")
            return
        new_idx = new_idx % len(models)
        target = models[new_idx]
        if target.name == backend.active_model_name and backend.proc is not None:
            return
        info = f"Switching model: {backend.active_model_name} -> {target.name} (history preserved: {len(history) // 2} turns)"
        if HAS_RICH and console is not None and sys.stdout.isatty():
            console.print(f"[yellow]{info}[/yellow]")
        else:
            print(info)
        try:
            backend.start(target, ctx=ctx_override)
            current_idx = new_idx
            ready = f"Ready: {backend.active_model_name} (ctx={backend.active_ctx})"
            if HAS_RICH and console is not None and sys.stdout.isatty():
                console.print(f"[green]{ready}[/green]")
            else:
                print(ready)
        except Exception as exc:
            print(f"Error switching model: {exc}", file=sys.stderr)

    try:
        while True:
            tag = backend.active_model_name or "llm"
            prompt_plain = f"[{tag}]> "
            prompt_ansi = f"\x1b[1;36m[{tag}]\x1b[0m> "
            ev = editor.read_line(prompt_plain, prompt_ansi)

            if ev.kind == "eof":
                break
            if ev.kind == "interrupt":
                continue
            if ev.kind == "next_model":
                switch_to_index(current_idx + 1)
                continue
            if ev.kind == "prev_model":
                switch_to_index(current_idx - 1)
                continue

            line = ev.text.strip()
            if not line:
                continue

            if line.startswith("/"):
                parts = line.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit"):
                    break
                if cmd == "/help":
                    print_help(console)
                    continue
                if cmd == "/clear":
                    history.clear()
                    print("Conversation history cleared.")
                    continue
                if cmd == "/model":
                    if not arg:
                        print_models_list(models, active_name=backend.active_model_name, console=console)
                    else:
                        if backend.is_remote:
                            print("Remote --url mode active: cannot switch local model.")
                            continue
                        target = resolve_model(models, arg)
                        if target is None:
                            print(f"Model not found: {arg}")
                            continue
                        if target not in models:
                            models.append(target)
                        switch_to_index(models.index(target))
                    continue
                if cmd == "/ctx":
                    if not arg.isdigit() or int(arg) <= 0:
                        print(f"Usage: /ctx <N> (current: {backend.active_ctx})")
                        continue
                    ctx_override = int(arg)
                    if backend.is_remote:
                        backend.active_ctx = ctx_override
                        print(f"Reference context updated to {ctx_override}.")
                    elif backend.active_model is not None:
                        try:
                            backend.start(backend.active_model, ctx=ctx_override)
                            print(f"Reloaded {backend.active_model_name} with ctx={backend.active_ctx}.")
                        except Exception as exc:
                            print(f"Error reloading with ctx={ctx_override}: {exc}", file=sys.stderr)
                    continue
                if cmd == "/max":
                    if not arg.isdigit() or int(arg) <= 0:
                        print(f"Usage: /max <N> (current: {max_tokens})")
                        continue
                    max_tokens = int(arg)
                    print(f"max_tokens updated to {max_tokens}.")
                    continue
                if cmd == "/system":
                    if not arg:
                        print(f"Current system prompt: {system_prompt or '(none)'}")
                    elif arg.lower() == "clear":
                        system_prompt = None
                        print("System prompt cleared.")
                    else:
                        system_prompt = arg
                        print("System prompt updated.")
                    continue

                print(f"Unknown command: {cmd}. Use /help to list commands.")
                continue

            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.extend(history)
            messages.append({"role": "user", "content": line})

            if backend.base_url is None:
                print("No active backend. Press Tab or use /model to load a model.")
                continue
            try:
                reply, metrics, interrupted = stream_chat_completion(
                    base_url=backend.base_url,
                    model_name=backend.active_model_name,
                    messages=messages,
                    max_tokens=max_tokens,
                    max_ctx=backend.active_ctx,
                )
            except Exception as exc:
                print(f"Generation error: {exc}", file=sys.stderr)
                continue

            if reply and not interrupted:
                history.append({"role": "user", "content": line})
                history.append({"role": "assistant", "content": reply})

            summary = format_metrics_line(metrics)
            if interrupted:
                summary = "[interrupted]  " + summary
            if HAS_RICH and console is not None and sys.stdout.isatty():
                console.print(Text(summary, style="dim cyan"))
            else:
                print(f"  [{summary}]")
    finally:
        backend.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
