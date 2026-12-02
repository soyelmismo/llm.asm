#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping persistent build/asm-lfm3-vk --serve-stdio."""

from __future__ import annotations

import codecs
import json
import math
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lfm3_format import (  # noqa: E402
    SEG_TEXT,
    SEG_TOKEN,
    build_prompt_segments_with_hint,
    normalize_tools,
    parse_lfm3_output,
)

MODEL_ID = os.environ.get("LFM3_MODEL_ID", "lfm3-1.7b-looped")
BIN_PATH = os.environ.get("LFM3_BIN", "/home/rot/llm-asm/build/asm-lfm3-vk")
MODEL_PATH = os.environ.get(
    "LFM3_MODEL_PATH", "/home/rot/llm-asm/models/lfm3-1.7b-looped-q4_0.lfm3bin"
)
CTX_LEN = int(os.environ.get("LFM3_CTX", "65536"))
DEFAULT_MAX_TOK = int(os.environ.get("LFM3_DEFAULT_MAX_TOK", "2048"))
MAX_TOK_CAP = int(os.environ.get("LFM3_MAX_TOK_CAP", "4096"))
DEFAULT_TEMP = float(os.environ.get("LFM3_DEFAULT_TEMP", "0.1"))
DEFAULT_TOPP = float(os.environ.get("LFM3_DEFAULT_TOPP", "0.95"))
HOST = os.environ.get("LFM3_HOST", "::")
PORT = int(os.environ.get("LFM3_PORT", "18089"))
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_CONCURRENT_CONNS = int(os.environ.get("LFM3_MAX_CONNS", "32"))
SOCKET_TIMEOUT_SECS = 30

PROTO_MAGIC = 0x334D464C  # "LFM3"
PROTO_VERSION = 2
TOK_END_MARKER = 0xFFFFFFFF

FINISH_MAP = {0: "stop", 1: "length", 2: "length"}
_TOOL_STREAM_MARKERS = ("<tool_call", "<|tool_call_start|>")
_TOOL_HOLD_LEN = max(len("<tool_call>"), len("<|tool_call_start|>")) - 1


class PromptTooLargeError(ValueError):
    pass


class RequestBodyError(ValueError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class TokenEvent:
    kind: str  # "meta" | "token" | "done"
    text: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _clamp_sampling(
    temperature: Any, top_p: Any, max_tokens: Any, seed: Any
) -> tuple[float, float, int, int]:
    temp = DEFAULT_TEMP
    if temperature is not None:
        try:
            t = float(temperature)
            if math.isfinite(t):
                temp = max(0.0, min(2.0, t))
        except (TypeError, ValueError, OverflowError):
            pass

    topp = DEFAULT_TOPP
    if top_p is not None:
        try:
            p = float(top_p)
            if math.isfinite(p):
                topp = max(0.01, min(1.0, p))
        except (TypeError, ValueError, OverflowError):
            pass

    mtok = DEFAULT_MAX_TOK
    if max_tokens is not None:
        try:
            m = int(max_tokens)
            if m > 0:
                mtok = min(m, MAX_TOK_CAP)
        except (TypeError, ValueError, OverflowError):
            pass

    sd = 0
    if seed is not None:
        try:
            sd = int(seed) & 0xFFFFFFFF
        except (TypeError, ValueError, OverflowError):
            pass
    if sd == 0:
        sd = int(time.time_ns() & 0xFFFFFFFF) or 1

    return temp, topp, mtok, sd


class Lfm3StdioEngine:
    """Manages a persistent asm-lfm3-vk --serve-stdio subprocess (protocol v2)."""

    def __init__(
        self,
        bin_path: str = BIN_PATH,
        model_path: str = MODEL_PATH,
        ctx_len: int = CTX_LEN,
    ):
        self.bin_path = bin_path
        self.model_path = model_path
        self.ctx_len = ctx_len
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[bytes] | None = None
        self._start()

    def _drain_stderr(self, pipe):
        try:
            for line in iter(pipe.readline, b""):
                sys.stderr.write("[asm-lfm3-vk] " + line.decode("utf-8", "replace"))
                sys.stderr.flush()
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _read_exact(self, n: int, timeout: float = 180.0) -> bytes:
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        buf = bytearray()
        deadline = time.monotonic() + timeout
        while len(buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Timed out reading from asm-lfm3-vk")
            r, _, _ = select.select([fd], [], [], min(rem, 1.0))
            if not r:
                if self.proc.poll() is not None:
                    raise RuntimeError("asm-lfm3-vk exited unexpectedly")
                continue
            chunk = os.read(fd, n - len(buf))
            if not chunk:
                raise RuntimeError("EOF from asm-lfm3-vk")
            buf.extend(chunk)
        return bytes(buf)

    def _write_all(self, data: bytes) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        fd = self.proc.stdin.fileno()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            n = os.write(fd, view[sent:])
            if n <= 0:
                raise RuntimeError("Failed writing to asm-lfm3-vk stdin")
            sent += n

    def _close_pipes(self, proc: subprocess.Popen[bytes]) -> None:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def _kill(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
            finally:
                self._close_pipes(proc)

    def _start(self) -> None:
        self._kill()
        cmd = [
            self.bin_path,
            "-m",
            self.model_path,
            "--ctx",
            str(self.ctx_len),
            "--serve-stdio",
        ]
        sys.stderr.write(f"[server] starting: {' '.join(cmd)}\n")
        sys.stderr.flush()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        threading.Thread(
            target=self._drain_stderr, args=(self.proc.stderr,), daemon=True
        ).start()
        try:
            banner = self._read_exact(8, timeout=60.0)
            magic, version = struct.unpack("<2I", banner)
            if magic != PROTO_MAGIC or version != PROTO_VERSION:
                raise RuntimeError(f"Bad ready banner: magic={magic:#x} ver={version}")
        except Exception:
            self._kill()
            raise
        sys.stderr.write("[server] model loaded and ready in VRAM (--serve-stdio v2)\n")
        sys.stderr.flush()

    def _ensure_alive(self) -> None:
        if self.proc is None or self.proc.poll() is not None:
            self._start()

    def close(self) -> None:
        with self.lock:
            proc = self.proc
            self.proc = None
            if proc is not None:
                try:
                    if proc.poll() is None and proc.stdin is not None:
                        os.write(proc.stdin.fileno(), struct.pack("<7I", 0, 0, 0, 0, 0, 0, 0))
                        proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except Exception:
                        pass
                finally:
                    self._close_pipes(proc)

    def generate(
        self,
        segments: list[tuple[int, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        ckpt_hint_segs: int = 0,
        timeout: float = 240.0,
    ) -> Iterator[TokenEvent]:
        """Serialize request to --serve-stdio v2 and yield TokenEvents."""
        if len(segments) > 65536:
            raise PromptTooLargeError("Too many prompt segments")

        payload = bytearray()
        payload.extend(
            struct.pack(
                "<7I",
                PROTO_MAGIC,
                len(segments),
                max_tokens,
                _f32_to_u32(temperature),
                _f32_to_u32(top_p),
                seed & 0xFFFFFFFF,
                max(0, min(int(ckpt_hint_segs), len(segments))),
            )
        )
        for seg_type, val in segments:
            if seg_type == SEG_TOKEN:
                payload.extend(struct.pack("<2I", SEG_TOKEN, int(val)))
            else:
                b = val if isinstance(val, (bytes, bytearray)) else str(val).encode("utf-8")
                if len(b) > 8192:
                    raise PromptTooLargeError("Text segment exceeds 8192-byte wire limit")
                payload.extend(struct.pack("<2I", SEG_TEXT, len(b)))
                payload.extend(b)

        with self.lock:
            self._ensure_alive()
            try:
                self._write_all(bytes(payload))
                resp_hdr = self._read_exact(12, timeout=timeout)
            except Exception:
                self._start()
                raise

            status, n_prompt, n_cached = struct.unpack("<3I", resp_hdr)
            if status != 0:
                raise PromptTooLargeError(
                    f"Prompt rejected by engine (status={status}, tokens={n_prompt})"
                )

            # Wrap meta yield inside try...finally so an early close ALWAYS drains the pipe
            finished = False
            try:
                yield TokenEvent(
                    kind="meta", prompt_tokens=n_prompt, cached_tokens=n_cached
                )

                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                comp_tokens = 0
                while True:
                    tok_hdr = self._read_exact(8, timeout=timeout)
                    tok_id, val2 = struct.unpack("<2I", tok_hdr)
                    if tok_id == TOK_END_MARKER:
                        finished = True
                        tail = decoder.decode(b"", final=True)
                        if tail:
                            yield TokenEvent(
                                kind="token",
                                text=tail,
                                prompt_tokens=n_prompt,
                                cached_tokens=n_cached,
                                completion_tokens=comp_tokens,
                            )
                        yield TokenEvent(
                            kind="done",
                            prompt_tokens=n_prompt,
                            cached_tokens=n_cached,
                            completion_tokens=comp_tokens,
                            finish_reason=FINISH_MAP.get(val2, "stop"),
                        )
                        return
                    raw_tok = self._read_exact(val2, timeout=timeout) if val2 > 0 else b""
                    comp_tokens += 1
                    piece = decoder.decode(raw_tok, final=False)
                    if piece:
                        yield TokenEvent(
                            kind="token",
                            text=piece,
                            prompt_tokens=n_prompt,
                            cached_tokens=n_cached,
                            completion_tokens=comp_tokens,
                        )
            finally:
                if not finished:
                    try:
                        drain_deadline = time.monotonic() + 15.0
                        while True:
                            rem = drain_deadline - time.monotonic()
                            if rem <= 0:
                                raise TimeoutError("drain timeout")
                            tok_hdr = self._read_exact(8, timeout=rem)
                            tok_id, val2 = struct.unpack("<2I", tok_hdr)
                            if tok_id == TOK_END_MARKER:
                                break
                            if val2 > 0:
                                self._read_exact(val2, timeout=rem)
                    except Exception:
                        sys.stderr.write("[server] restarting engine after aborted stream\n")
                        sys.stderr.flush()
                        self._start()


def _parse_stop_sequences(stop_val: Any) -> list[str]:
    if not stop_val:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    return []


def _apply_stop_sequences(text: str, stops: list[str]) -> tuple[str, bool]:
    earliest = -1
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    if earliest != -1:
        return text[:earliest], True
    return text, False


def _find_tool_marker(buf: str) -> int:
    earliest = -1
    for m in _TOOL_STREAM_MARKERS:
        idx = buf.find(m)
        if idx != -1 and (earliest == -1 or idx < earliest):
            earliest = idx
    return earliest


def _might_be_tool_call_prefix(s: str) -> bool:
    stripped = s.lstrip()
    if not stripped:
        return True
    prefixes = (
        "<tool_call>",
        "<function=",
        "<|tool_call_start|>",
        "{",
        "[",
        "```",
    )
    for p in prefixes:
        if stripped.startswith(p) or p.startswith(stripped):
            return True
    return False


def _make_usage(prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> dict[str, Any]:
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cached_tokens > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return usage


def make_handler(engine: Any, model_id: str = MODEL_ID):
    conn_sem = threading.BoundedSemaphore(MAX_CONCURRENT_CONNS)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = SOCKET_TIMEOUT_SECS

        def handle(self):
            if not conn_sem.acquire(blocking=False):
                try:
                    self.connection.sendall(
                        b"HTTP/1.1 503 Service Unavailable\r\n"
                        b"Content-Type: application/json\r\n"
                        b"Connection: close\r\n"
                        b"Content-Length: 41\r\n\r\n"
                        b'{"error":{"message":"Server overloaded"}}'
                    )
                except Exception:
                    pass
                return
            try:
                super().handle()
            finally:
                conn_sem.release()

        def log_message(self, fmt, *args):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, status: int, obj: dict[str, Any], close: bool = False) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if close or status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _send_sse(self, obj: dict[str, Any]) -> None:
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

        def _read_request_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                out = bytearray()
                while True:
                    line = self.rfile.readline(65536)
                    if not line:
                        raise RequestBodyError(400, "Incomplete chunked request")
                    size_str = line.split(b";", 1)[0].strip()
                    try:
                        chunk_size = int(size_str, 16)
                    except ValueError as e:
                        raise RequestBodyError(400, "Invalid chunk size") from e
                    if chunk_size < 0:
                        raise RequestBodyError(400, "Negative chunk size")
                    if chunk_size == 0:
                        # Consume trailing CRLF / trailer headers
                        while True:
                            tr = self.rfile.readline(65536)
                            if not tr or tr in (b"\r\n", b"\n"):
                                break
                        return bytes(out)
                    if len(out) + chunk_size > MAX_BODY_BYTES:
                        raise RequestBodyError(413, "Request body too large")
                    chunk = self.rfile.read(chunk_size)
                    if len(chunk) != chunk_size:
                        raise RequestBodyError(400, "Truncated chunk body")
                    out.extend(chunk)
                    crlf = self.rfile.read(2)
                    if crlf not in (b"\r\n", b"\n"):
                        raise RequestBodyError(400, "Missing chunk CRLF")

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return b"{}"
            try:
                length = int(raw_len)
            except ValueError as e:
                raise RequestBodyError(400, "Invalid Content-Length") from e
            if length < 0:
                raise RequestBodyError(400, "Negative Content-Length")
            if length > MAX_BODY_BYTES:
                raise RequestBodyError(413, "Request body too large")
            if length == 0:
                return b"{}"
            data = self.rfile.read(length)
            if len(data) != length:
                raise RequestBodyError(400, "Truncated request body")
            return data

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": model_id})
                return
            if path in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_id,
                                "object": "model",
                                "created": 1733000000,
                                "owned_by": "pc-rx470",
                            }
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            try:
                path = self.path.split("?", 1)[0]
                raw_body = self._read_request_body()
                try:
                    req = json.loads(raw_body.decode("utf-8"))
                except Exception as e:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                    return
                if not isinstance(req, dict):
                    self._send_json(
                        400, {"error": {"message": "Request body must be a JSON object"}}
                    )
                    return

                model = str(req.get("model") or model_id)
                stream = bool(req.get("stream", False))
                max_tok_req = req.get("max_completion_tokens", req.get("max_tokens"))
                temp, topp, max_tok, seed = _clamp_sampling(
                    req.get("temperature"), req.get("top_p"), max_tok_req, req.get("seed")
                )
                stops = _parse_stop_sequences(req.get("stop"))
                created = int(time.time())

                if path in ("/v1/chat/completions", "/chat/completions"):
                    self._handle_chat(
                        req, model, stream, temp, topp, max_tok, seed, stops, created
                    )
                    return
                if path in ("/v1/completions", "/completions"):
                    self._handle_completion(
                        req, model, temp, topp, max_tok, seed, stops, created
                    )
                    return
                self._send_json(404, {"error": {"message": "Not found"}})
            except RequestBodyError as e:
                self._send_json(e.status, {"error": {"message": e.message}}, close=True)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                self.close_connection = True
            except Exception as e:
                sys.stderr.write(f"[error] unhandled POST error: {e}\n")
                sys.stderr.flush()
                try:
                    self._send_json(
                        500, {"error": {"message": "Internal server error"}}, close=True
                    )
                except Exception:
                    self.close_connection = True

        def _handle_chat(
            self,
            req: dict[str, Any],
            model: str,
            stream: bool,
            temp: float,
            topp: float,
            max_tok: int,
            seed: int,
            stops: list[str],
            created: int,
        ) -> None:
            messages = req.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(
                    400, {"error": {"message": "messages must be a non-empty list"}}
                )
                return
            tools = req.get("tools")
            tool_choice = req.get("tool_choice")
            has_tools = bool(normalize_tools(tools)) and tool_choice != "none"

            ct_kwargs = req.get("chat_template_kwargs")
            enable_thinking = True
            if isinstance(ct_kwargs, dict) and "enable_thinking" in ct_kwargs:
                enable_thinking = bool(ct_kwargs["enable_thinking"])

            try:
                segments, ckpt_hint_segs = build_prompt_segments_with_hint(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    enable_thinking=enable_thinking,
                )
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid prompt payload: {e}"}})
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"

            if stream:
                self._stream_chat(
                    req_id, model, created, segments, ckpt_hint_segs, tools, has_tools,
                    max_tok, temp, topp, seed, stops,
                )
                return

            try:
                raw_parts: list[str] = []
                prompt_tokens = 0
                cached_tokens = 0
                completion_tokens = 0
                finish_reason = "stop"
                gen = engine.generate(
                    segments, max_tok, temp, topp, seed, ckpt_hint_segs=ckpt_hint_segs
                )
                try:
                    for ev in gen:
                        if ev.kind == "meta":
                            prompt_tokens = ev.prompt_tokens
                            cached_tokens = ev.cached_tokens
                        elif ev.kind == "token":
                            raw_parts.append(ev.text)
                            completion_tokens = ev.completion_tokens
                            if stops:
                                joined = "".join(raw_parts)
                                trimmed, hit = _apply_stop_sequences(joined, stops)
                                if hit:
                                    raw_parts = [trimmed]
                                    finish_reason = "stop"
                                    break
                        elif ev.kind == "done":
                            prompt_tokens = ev.prompt_tokens
                            cached_tokens = ev.cached_tokens
                            completion_tokens = ev.completion_tokens
                            finish_reason = ev.finish_reason
                finally:
                    gen.close()
            except PromptTooLargeError as e:
                self._send_json(
                    400, {"error": {"message": str(e), "code": "context_length_exceeded"}}
                )
                return
            except Exception as e:
                sys.stderr.write(f"[error] chat generate: {e}\n")
                sys.stderr.flush()
                self._send_json(500, {"error": {"message": "Inference error"}}, close=True)
                return

            parsed = parse_lfm3_output(
                "".join(raw_parts), tools=tools if has_tools else None
            )
            msg: dict[str, Any] = {"role": "assistant", "content": parsed.content}
            if parsed.reasoning_content is not None:
                msg["reasoning_content"] = parsed.reasoning_content
            if parsed.tool_calls:
                msg["tool_calls"] = parsed.tool_calls
                finish_reason = "tool_calls"

            self._send_json(
                200,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": _make_usage(prompt_tokens, completion_tokens, cached_tokens),
                },
            )

        def _stream_chat(
            self,
            req_id: str,
            model: str,
            created: int,
            segments: list[tuple[int, Any]],
            ckpt_hint_segs: int,
            tools: Any,
            has_tools: bool,
            max_tok: int,
            temp: float,
            topp: float,
            seed: int,
            stops: list[str],
        ) -> None:
            gen = engine.generate(
                segments, max_tok, temp, topp, seed, ckpt_hint_segs=ckpt_hint_segs
            )
            try:
                try:
                    first_ev = next(gen)
                except PromptTooLargeError as e:
                    self._send_json(
                        400,
                        {"error": {"message": str(e), "code": "context_length_exceeded"}},
                    )
                    return
                except Exception as e:
                    sys.stderr.write(f"[error] stream init: {e}\n")
                    sys.stderr.flush()
                    self._send_json(
                        500, {"error": {"message": "Inference error"}}, close=True
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def _chunk(
                    delta: dict[str, Any],
                    finish: str | None = None,
                    usage: dict[str, Any] | None = None,
                ):
                    obj: dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    if usage is not None:
                        obj["usage"] = usage
                    self._send_sse(obj)

                prompt_tokens = first_ev.prompt_tokens
                cached_tokens = first_ev.cached_tokens
                completion_tokens = 0
                finish_reason = "stop"
                stop_hit = False

                tool_hold = _TOOL_HOLD_LEN if has_tools else 0
                stop_hold = max((len(s) for s in stops), default=0) - 1 if stops else 0
                content_hold = max(tool_hold, stop_hold)

                state = "start"
                buf = ""
                full_post_think = ""

                _chunk({"role": "assistant", "content": ""})

                for ev in gen:
                    if ev.kind == "done":
                        prompt_tokens = ev.prompt_tokens
                        cached_tokens = ev.cached_tokens
                        completion_tokens = ev.completion_tokens
                        finish_reason = ev.finish_reason
                        break
                    if ev.kind != "token":
                        continue

                    completion_tokens = ev.completion_tokens
                    buf += ev.text

                    while buf:
                        if state == "start":
                            if buf.startswith("<think>"):
                                buf = buf[len("<think>") :]
                                if buf.startswith("\n"):
                                    buf = buf[1:]
                                state = "think"
                                continue
                            if "<think>".startswith(buf):
                                break
                            state = "post_think_probe" if has_tools else "content"
                            continue

                        if state == "think":
                            end_idx = buf.find("</think>")
                            if end_idx != -1:
                                piece = buf[:end_idx]
                                if piece:
                                    _chunk({"reasoning_content": piece})
                                buf = buf[end_idx + len("</think>") :].lstrip("\n")
                                state = "post_think_probe" if has_tools else "content"
                                continue
                            keep = len("</think>") - 1
                            if len(buf) > keep:
                                emit = buf[:-keep]
                                buf = buf[-keep:]
                                _chunk({"reasoning_content": emit})
                            break

                        if state == "post_think_probe":
                            if _find_tool_marker(buf) != -1:
                                full_post_think += buf
                                buf = ""
                                state = "tool_buf"
                                break
                            if _might_be_tool_call_prefix(buf) and len(buf) < 64:
                                break
                            if _might_be_tool_call_prefix(buf):
                                full_post_think += buf
                                buf = ""
                                state = "tool_buf"
                                break
                            state = "content"
                            continue

                        if state == "tool_buf":
                            full_post_think += buf
                            buf = ""
                            break

                        if state == "content":
                            if stops:
                                trimmed, hit = _apply_stop_sequences(buf, stops)
                                if hit:
                                    if trimmed:
                                        _chunk({"content": trimmed})
                                    buf = ""
                                    finish_reason = "stop"
                                    stop_hit = True
                                    break
                            if has_tools:
                                midx = _find_tool_marker(buf)
                                if midx != -1:
                                    if midx > 0:
                                        _chunk({"content": buf[:midx]})
                                    full_post_think += buf[midx:]
                                    buf = ""
                                    state = "tool_buf"
                                    break
                            if len(buf) > content_hold:
                                emit_end = len(buf) - content_hold
                                emit = buf[:emit_end]
                                buf = buf[emit_end:]
                                _chunk({"content": emit})
                            break

                    if stop_hit:
                        break

                # Flush buffered tail at end of generation
                if state == "think" and buf:
                    _chunk({"reasoning_content": buf})
                    buf = ""
                elif state in ("post_think_probe", "tool_buf"):
                    combined = full_post_think + buf
                    buf = ""
                    if stops:
                        combined, _ = _apply_stop_sequences(combined, stops)
                    parsed = parse_lfm3_output(
                        combined.strip(), tools=tools if has_tools else None
                    )
                    if parsed.content:
                        _chunk({"content": parsed.content})
                    if parsed.tool_calls:
                        for i, tc in enumerate(parsed.tool_calls):
                            _chunk(
                                {
                                    "tool_calls": [
                                        {
                                            "index": i,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": tc["function"]["arguments"],
                                            },
                                        }
                                    ]
                                }
                            )
                        finish_reason = "tool_calls"
                elif buf:
                    if stops:
                        buf, _ = _apply_stop_sequences(buf, stops)
                    if buf:
                        _chunk({"content": buf})

                _chunk(
                    {},
                    finish=finish_reason,
                    usage=_make_usage(prompt_tokens, completion_tokens, cached_tokens),
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                sys.stderr.write("[http] client disconnected during SSE stream\n")
                sys.stderr.flush()
            except Exception as e:
                sys.stderr.write(f"[error] stream: {e}\n")
                sys.stderr.flush()
            finally:
                gen.close()

        def _handle_completion(
            self,
            req: dict[str, Any],
            model: str,
            temp: float,
            topp: float,
            max_tok: int,
            seed: int,
            stops: list[str],
            created: int,
        ) -> None:
            prompt = str(req.get("prompt", ""))
            segments, ckpt_hint_segs = build_prompt_segments_with_hint(
                [{"role": "user", "content": prompt}]
            )
            try:
                raw_parts: list[str] = []
                prompt_tokens = 0
                cached_tokens = 0
                completion_tokens = 0
                finish_reason = "stop"
                gen = engine.generate(
                    segments, max_tok, temp, topp, seed, ckpt_hint_segs=ckpt_hint_segs
                )
                try:
                    for ev in gen:
                        if ev.kind == "meta":
                            prompt_tokens = ev.prompt_tokens
                            cached_tokens = ev.cached_tokens
                        elif ev.kind == "token":
                            raw_parts.append(ev.text)
                            completion_tokens = ev.completion_tokens
                            if stops:
                                joined = "".join(raw_parts)
                                trimmed, hit = _apply_stop_sequences(joined, stops)
                                if hit:
                                    raw_parts = [trimmed]
                                    finish_reason = "stop"
                                    break
                        elif ev.kind == "done":
                            prompt_tokens = ev.prompt_tokens
                            cached_tokens = ev.cached_tokens
                            completion_tokens = ev.completion_tokens
                            finish_reason = ev.finish_reason
                finally:
                    gen.close()
            except PromptTooLargeError as e:
                self._send_json(400, {"error": {"message": str(e)}})
                return
            except Exception as e:
                sys.stderr.write(f"[error] completion generate: {e}\n")
                sys.stderr.flush()
                self._send_json(500, {"error": {"message": "Inference error"}}, close=True)
                return

            text = "".join(raw_parts)
            if stops:
                text, _ = _apply_stop_sequences(text, stops)
            self._send_json(
                200,
                {
                    "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                    "usage": _make_usage(prompt_tokens, completion_tokens, cached_tokens),
                },
            )

    return Handler


class DualStackHTTPServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    daemon_threads = True

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


if __name__ == "__main__":
    eng = Lfm3StdioEngine()
    srv = DualStackHTTPServer((HOST, PORT), make_handler(eng, MODEL_ID))
    sys.stderr.write(
        f"[server] listening dual-stack on [{HOST}]:{PORT} (model={MODEL_ID}, ctx={CTX_LEN})\n"
    )
    sys.stderr.flush()
    try:
        srv.serve_forever()
    finally:
        eng.close()
