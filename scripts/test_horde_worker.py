#!/usr/bin/env python3
"""Unit and integration tests for scripts/horde_worker.py using local mock HTTP servers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import email.utils
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
import os
import sys
import threading
import time
from typing import Any
import unittest
import urllib.error
import urllib.request
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import horde_worker as hw


class _MockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _start_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[_MockServer, str]:
    srv = _MockServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class TestHordeWorker(unittest.TestCase):
    def setUp(self) -> None:
        self._servers: list[_MockServer] = []

    def tearDown(self) -> None:
        for srv in self._servers:
            srv.shutdown()
            srv.server_close()

    def _spawn(self, handler_cls: type[BaseHTTPRequestHandler]) -> str:
        srv, url = _start_server(handler_cls)
        self._servers.append(srv)
        return url

    def _make_logger(self, secret: str) -> tuple[logging.Logger, _ListLogHandler]:
        logger = logging.getLogger(f"test_horde_{self._testMethodName}")
        logger.handlers.clear()
        logger.filters.clear()
        logger.propagate = False
        logger.setLevel(logging.DEBUG)
        buf = _ListLogHandler()
        buf.setFormatter(hw.ApiKeyMaskFormatter("%(levelname)s %(message)s", secret=secret))
        flt = hw.ApiKeyMaskFilter(secret)
        logger.addFilter(flt)
        buf.addFilter(flt)
        logger.addHandler(buf)
        return logger, buf

    def test_health_autodetection_and_overrides(self) -> None:
        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({
                        "status": "ok",
                        "model": "Nanbeige4.3-3B-Q4",
                        "max_seq": 32768,
                        "max_slots": 4,
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

        backend_url = self._spawn(BackendHandler)
        health = hw.fetch_backend_health(backend_url)
        self.assertEqual(health.model, "Nanbeige4.3-3B-Q4")
        self.assertEqual(health.max_seq, 32768)
        self.assertEqual(health.max_slots, 4)

        parser = hw.build_arg_parser()
        args = parser.parse_args(["--backend-url", backend_url, "--api-key", "k123"])
        cfg = hw.resolve_config(args, health)
        self.assertEqual(cfg.horde_model, "Nanbeige4.3-3B-Q4")
        self.assertEqual(cfg.max_context_length, 32768)
        self.assertEqual(cfg.threads, 4)

        args_ov = parser.parse_args([
            "--backend-url", backend_url,
            "--api-key", "k123",
            "--horde-model", "custom/model",
            "--max-context-length", "8192",
            "--threads", "2",
            "--nsfw",
            "--priority-usernames", "alice,bob", "carol",
        ])
        cfg_ov = hw.resolve_config(args_ov, health)
        self.assertEqual(cfg_ov.horde_model, "custom/model")
        self.assertEqual(cfg_ov.max_context_length, 8192)
        self.assertEqual(cfg_ov.threads, 2)
        self.assertTrue(cfg_ov.nsfw)
        self.assertEqual(cfg_ov.priority_usernames, ["alice", "bob", "carol"])

        args_alias = parser.parse_args([
            "--backend-url", backend_url,
            "--api-key", "k123",
            "--model-name", "Nanbeige/Nanbeige4.3-3B",
        ])
        cfg_alias = hw.resolve_config(args_alias, health)
        self.assertEqual(cfg_alias.horde_model, "Nanbeige/Nanbeige4.3-3B")

    def test_full_cycle_pop_completion_submit(self) -> None:
        state: dict[str, Any] = {
            "pop_headers": {},
            "pop_body": {},
            "comp_body": {},
            "submit_headers": {},
            "submit_body": {},
        }
        secret = "SUPER_SECRET_HORDE_KEY_999"

        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                state["comp_body"] = json.loads(self.rfile.read(length))
                resp = json.dumps({
                    "choices": [{"text": "Hello from llm-asm!"}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class HordeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/v2/generate/text/pop":
                    state["pop_headers"] = {k.lower(): v for k, v in self.headers.items()}
                    state["pop_body"] = body
                    resp = json.dumps({
                        "id": "job-abc-123",
                        "payload": {
                            "prompt": "Once upon a time",
                            "max_length": 128,
                            "temperature": 0.75,
                            "top_p": 0.92,
                            "top_k": 40,
                            "rep_pen": 1.12,
                            "stop_sequence": ["\nUser:", "", "END", "STOP", "X", "EXTRA"],
                            "seed": 424242,
                        },
                    }).encode("utf-8")
                elif self.path == "/api/v2/generate/text/submit":
                    state["submit_headers"] = {k.lower(): v for k, v in self.headers.items()}
                    state["submit_body"] = body
                    resp = json.dumps({"reward": 1.0}).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(HordeHandler)
        logger, _ = self._make_logger(secret)

        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key=secret,
            worker_name="test-worker",
            horde_model="Nanbeige4.3-3B",
            max_length=256,
            max_context_length=16384,
            threads=1,
            nsfw=True,
            priority_usernames=["alice"],
            poll_interval=0.05,
            prompt_format="raw",
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        rc = worker.run(once=True)
        self.assertEqual(rc, 0)
        self.assertEqual(worker.completed_jobs, 1)
        self.assertEqual(worker.faulted_jobs, 0)

        # Verify headers on /pop and /submit
        self.assertEqual(state["pop_headers"].get("apikey"), secret)
        self.assertEqual(state["pop_headers"].get("client-agent"), hw.CLIENT_AGENT)
        self.assertEqual(state["submit_headers"].get("apikey"), secret)
        self.assertEqual(state["submit_headers"].get("client-agent"), hw.CLIENT_AGENT)
        pop_ua = state["pop_headers"].get("user-agent", "")
        sub_ua = state["submit_headers"].get("user-agent", "")
        self.assertEqual(pop_ua, hw.CLIENT_AGENT)
        self.assertEqual(sub_ua, hw.CLIENT_AGENT)
        self.assertNotIn("Python-urllib", pop_ua)
        self.assertNotIn("Python-urllib", sub_ua)

        # Verify /pop payload
        self.assertEqual(state["pop_body"]["name"], "test-worker")
        self.assertEqual(state["pop_body"]["models"], ["Nanbeige4.3-3B"])
        self.assertEqual(state["pop_body"]["max_length"], 256)
        self.assertEqual(state["pop_body"]["max_context_length"], 16384)
        self.assertEqual(state["pop_body"]["threads"], 1)
        self.assertEqual(state["pop_body"]["bridge_agent"], hw.CLIENT_AGENT)
        self.assertEqual(state["pop_body"]["bridge_version"], 1)
        self.assertTrue(state["pop_body"]["nsfw"])
        self.assertEqual(state["pop_body"]["priority_usernames"], ["alice"])
        self.assertEqual(state["pop_body"]["softprompts"], [])

        # Verify /v1/completions forwarding
        comp = state["comp_body"]
        self.assertEqual(comp["prompt"], "Once upon a time")
        self.assertEqual(comp["max_tokens"], 128)
        self.assertAlmostEqual(comp["temperature"], 0.75)
        self.assertAlmostEqual(comp["top_p"], 0.92)
        self.assertEqual(comp["top_k"], 40)
        self.assertAlmostEqual(comp["repetition_penalty"], 1.12)
        self.assertEqual(comp["stop"], ["\nUser:", "END", "STOP", "X"])
        self.assertEqual(comp["seed"], 424242)
        self.assertIs(comp["stream"], False)

        # Verify /submit payload
        self.assertEqual(
            state["submit_body"],
            {
                "id": "job-abc-123",
                "generation": "Hello from llm-asm!",
                "seed": "424242",
                "state": "ok",
            },
        )

    def test_max_length_clamping(self) -> None:
        req_hi, _ = hw.map_horde_job_to_completion(
            {"prompt": "hi", "max_length": 9999}, worker_max_length=256
        )
        self.assertEqual(req_hi["max_tokens"], 256)

        req_lo, _ = hw.map_horde_job_to_completion(
            {"prompt": "hi", "max_length": -5}, worker_max_length=256
        )
        self.assertEqual(req_lo["max_tokens"], 1)

    def test_backend_500_submits_faulted(self) -> None:
        submits: list[dict[str, Any]] = []

        class FailingBackend(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error": "boom"}')

        class HordeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/v2/generate/text/pop":
                    resp = json.dumps({
                        "id": "job-fail-1",
                        "payload": {"prompt": "test", "max_length": 16},
                    }).encode("utf-8")
                else:
                    submits.append(body)
                    resp = json.dumps({"reward": 0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(FailingBackend)
        horde_url = self._spawn(HordeHandler)
        logger, _ = self._make_logger("key-fault")

        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-fault",
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        self.assertEqual(worker.run(once=True), 0)
        self.assertEqual(worker.completed_jobs, 0)
        self.assertEqual(worker.faulted_jobs, 1)
        self.assertEqual(
            submits,
            [{"id": "job-fail-1", "generation": "", "state": "faulted"}],
        )

    def test_empty_queue_id_none(self) -> None:
        calls = {"comp": 0, "submit": 0}

        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                calls["comp"] += 1
                self.send_response(200)
                self.end_headers()

        class HordeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/api/v2/generate/text/submit":
                    calls["submit"] += 1
                resp = json.dumps({"id": None, "payload": None}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(HordeHandler)
        logger, _ = self._make_logger("key-empty")
        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-empty",
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        self.assertEqual(worker.run(once=True), 0)
        self.assertEqual(calls["comp"], 0)
        self.assertEqual(calls["submit"], 0)

    def test_backoff_on_429_and_503(self) -> None:
        attempts = {"pop": 0}
        submits: list[dict[str, Any]] = []

        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                resp = json.dumps({"choices": [{"text": "recovered"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class HordeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/v2/generate/text/pop":
                    attempts["pop"] += 1
                    if attempts["pop"] == 1:
                        self.send_response(429)
                        self.send_header("Retry-After", "0.01")
                        self.end_headers()
                        self.wfile.write(b'{"message": "rate limited"}')
                        return
                    if attempts["pop"] == 2:
                        self.send_response(503)
                        self.end_headers()
                        self.wfile.write(b'{"message": "unavailable"}')
                        return
                    resp = json.dumps({
                        "id": "job-ok-3",
                        "payload": {"prompt": "hi", "max_length": 16, "seed": 7},
                    }).encode("utf-8")
                else:
                    submits.append(body)
                    resp = json.dumps({"reward": 1.0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(HordeHandler)
        logger, _ = self._make_logger("key-backoff")
        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-backoff",
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        recorded_delays: list[float] = []
        orig_backoff = hw.compute_backoff_seconds

        def _fast_backoff(attempt: int, base: float = 1.0, cap: float = 30.0, retry_after: float | None = None) -> float:
            d = orig_backoff(attempt, base=base, cap=cap, retry_after=retry_after)
            recorded_delays.append(d)
            return 0.01

        with mock.patch.object(hw, "compute_backoff_seconds", side_effect=_fast_backoff):
            rc = worker.run(once=True)

        self.assertEqual(rc, 0)
        self.assertEqual(attempts["pop"], 3)
        self.assertEqual(len(recorded_delays), 2)
        self.assertTrue(all(0.0 < d <= hw.MAX_BACKOFF_SECONDS for d in recorded_delays))
        self.assertEqual(len(submits), 1)
        self.assertEqual(submits[0]["state"], "ok")

    def test_fatal_401_and_no_apikey_leak(self) -> None:
        secret = "TOP_SECRET_APIKEY_DO_NOT_LOG_42"
        pop_calls = {"n": 0}

        class Horde401(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                pop_calls["n"] += 1
                self.send_response(401)
                self.end_headers()
                # Deliberately echo secret in error body to verify masking!
                self.wfile.write(f"Invalid apikey {secret}".encode("utf-8"))

        horde_url = self._spawn(Horde401)
        logger, log_buf = self._make_logger(secret)
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:1",
            horde_url=horde_url,
            api_key=secret,
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        rc = worker.run(once=False)
        self.assertEqual(rc, 2)
        self.assertEqual(pop_calls["n"], 1)  # Aborted immediately, no loop
        joined = "\n".join(log_buf.messages)
        self.assertIn("401", joined)
        self.assertNotIn(secret, joined)

    def test_concurrency_two_threads(self) -> None:
        lock = threading.Lock()
        tracker = {"in_flight": 0, "max_in_flight": 0, "pop_idx": 0}
        submits: list[dict[str, Any]] = []
        both_started = threading.Barrier(2, timeout=3.0)

        class SlowBackend(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                with lock:
                    tracker["in_flight"] += 1
                    tracker["max_in_flight"] = max(
                        tracker["max_in_flight"], tracker["in_flight"]
                    )
                try:
                    both_started.wait()
                    time.sleep(0.05)
                finally:
                    with lock:
                        tracker["in_flight"] -= 1

                resp = json.dumps({
                    "choices": [{"text": f"out:{body['prompt']}"}]
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        worker_ref: dict[str, hw.HordeWorker] = {}

        class TwoJobHorde(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/v2/generate/text/pop":
                    with lock:
                        idx = tracker["pop_idx"]
                        tracker["pop_idx"] += 1
                    if idx < 2:
                        resp = json.dumps({
                            "id": f"job-par-{idx}",
                            "payload": {"prompt": f"p{idx}", "max_length": 16, "seed": idx + 1},
                        }).encode("utf-8")
                    else:
                        worker_ref["w"].request_stop()
                        resp = json.dumps({"id": None}).encode("utf-8")
                else:
                    with lock:
                        submits.append(body)
                    resp = json.dumps({"reward": 1.0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(SlowBackend)
        horde_url = self._spawn(TwoJobHorde)
        logger, _ = self._make_logger("key-par")
        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-par",
            worker_name="w-par",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=2,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        worker_ref["w"] = worker
        rc = worker.run(once=False)
        self.assertEqual(rc, 0)
        self.assertEqual(tracker["max_in_flight"], 2)
        self.assertEqual(worker.completed_jobs, 2)
        self.assertEqual({s["id"] for s in submits}, {"job-par-0", "job-par-1"})
        self.assertTrue(all(s["state"] == "ok" for s in submits))

    def test_cli_check_mode(self) -> None:
        horde_hits = {"n": 0}
        secret = "CHECK_MODE_SECRET_KEY"

        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_GET(self) -> None:
                body = json.dumps({
                    "status": "ok",
                    "model": "Nanbeige4.3-3B",
                    "max_seq": 16384,
                    "max_slots": 2,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class HordeHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                horde_hits["n"] += 1
                self.send_response(500)
                self.end_headers()

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(HordeHandler)

        out = io.StringIO()
        with mock.patch("sys.stdout", out):
            rc = hw.main([
                "--backend-url", backend_url,
                "--horde-url", horde_url,
                "--api-key", secret,
                "--check",
            ])

        self.assertEqual(rc, 0)
        self.assertEqual(horde_hits["n"], 0)
        printed = out.getvalue()
        self.assertNotIn(secret, printed)
        summary = json.loads(printed)
        self.assertEqual(summary["horde_model"], "Nanbeige4.3-3B")
        self.assertEqual(summary["max_context_length"], 16384)
        self.assertEqual(summary["threads"], 2)
        self.assertEqual(summary["api_key"], "***")


    def test_submit_retry_on_503_without_faulted(self) -> None:
        counts = {"comp": 0, "submit": 0}
        submit_payloads: list[dict[str, Any]] = []

        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                counts["comp"] += 1
                resp = json.dumps({"choices": [{"text": "precious output"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class FlakySubmitHorde(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                if self.path == "/api/v2/generate/text/pop":
                    resp = json.dumps({
                        "id": "job-sub-retry",
                        "payload": {"prompt": "hello", "max_length": 32, "seed": 99},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                counts["submit"] += 1
                submit_payloads.append(body)
                if counts["submit"] <= 2:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"message": "try again"}')
                    return
                resp = json.dumps({"reward": 1.0}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(FlakySubmitHorde)
        logger, _ = self._make_logger("key-sub-retry")
        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-sub-retry",
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        with mock.patch.object(hw, "compute_backoff_seconds", return_value=0.01):
            rc = worker.run(once=True)

        self.assertEqual(rc, 0)
        self.assertEqual(counts["comp"], 1)
        self.assertEqual(counts["submit"], 3)
        self.assertEqual(worker.completed_jobs, 1)
        self.assertEqual(worker.faulted_jobs, 0)
        self.assertTrue(all(p["state"] == "ok" for p in submit_payloads))
        self.assertTrue(all(p["generation"] == "precious output" for p in submit_payloads))

    def test_submit_401_triggers_exit_code_2(self) -> None:
        class BackendHandler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                resp = json.dumps({"choices": [{"text": "ok"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        class AuthFailSubmitHorde(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/api/v2/generate/text/pop":
                    resp = json.dumps({
                        "id": "job-auth-fail",
                        "payload": {"prompt": "hi", "max_length": 16, "seed": 5},
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"message": "unauthorized"}')

        backend_url = self._spawn(BackendHandler)
        horde_url = self._spawn(AuthFailSubmitHorde)
        logger, _ = self._make_logger("key-sub-401")
        cfg = hw.WorkerConfig(
            backend_url=backend_url,
            horde_url=horde_url,
            api_key="key-sub-401",
            worker_name="w",
            horde_model="m",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.05,
        )
        worker = hw.HordeWorker(cfg, logger=logger)
        rc = worker.run(once=True)
        self.assertEqual(rc, 2)
        self.assertEqual(worker.completed_jobs, 0)

    def test_apikey_masking_across_300_byte_boundary_and_exc_info(self) -> None:
        secret = "SECRET_BOUNDARY_KEY_XYZ123456789"
        # Place secret starting at offset 290 so it straddles the 300-byte truncation boundary
        body_with_boundary_secret = ("A" * 290) + secret + ("B" * 50)

        class BoundaryErrorServer(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(500)
                self.end_headers()
                self.wfile.write(body_with_boundary_secret.encode("utf-8"))

        url = self._spawn(BoundaryErrorServer)
        with self.assertRaises(hw.RetryableHttpError) as ctx:
            hw.http_json_request(
                f"{url}/test",
                method="POST",
                payload={"x": 1},
                secret_to_mask=secret,
            )
        err_msg = str(ctx.exception)
        self.assertNotIn(secret, err_msg)
        self.assertNotIn(secret[:10], err_msg)
        self.assertIn("***", err_msg)

        # Verify ApiKeyMaskFormatter scrubs Exception args and exc_info tracebacks
        logger, log_buf = self._make_logger(secret)
        try:
            raise ValueError(f"leaked token={secret}")
        except ValueError as exc:
            logger.error("Wrapped exception: %s", exc)
            logger.exception("Traceback with secret")

        joined = "\n".join(log_buf.messages)
        self.assertNotIn(secret, joined)
        self.assertIn("***", joined)

    def test_parse_retry_after_rfc7231(self) -> None:
        self.assertEqual(hw._parse_retry_after({"Retry-After": "5"}), 5.0)
        self.assertEqual(hw._parse_retry_after({"Retry-After": "-2"}), 0.0)

        future_dt = datetime.now(timezone.utc) + timedelta(seconds=15)
        future_hdr = email.utils.format_datetime(future_dt, usegmt=True)
        parsed_future = hw._parse_retry_after({"Retry-After": future_hdr})
        self.assertIsNotNone(parsed_future)
        assert parsed_future is not None
        self.assertGreater(parsed_future, 5.0)
        self.assertLessEqual(parsed_future, 20.0)

        past_dt = datetime.now(timezone.utc) - timedelta(seconds=60)
        past_hdr = email.utils.format_datetime(past_dt, usegmt=True)
        self.assertEqual(hw._parse_retry_after({"Retry-After": past_hdr}), 0.0)

        self.assertIsNone(hw._parse_retry_after({"Retry-After": "not-a-valid-date"}))
        self.assertIsNone(hw._parse_retry_after({}))

    def test_chatml_passthrough_unmodified(self) -> None:
        raw_chatml = "<|im_start|>user\nhola<|im_end|>\n<|im_start|>assistant\n"
        adapted, stops = hw.adapt_prompt_for_chatml(raw_chatml, enable_thinking=False)
        self.assertEqual(adapted, raw_chatml)
        self.assertEqual(stops, ["<|im_end|>", "<|endoftext|>"])

    def test_chatml_kobold_input_output_with_and_without_system(self) -> None:
        p_no_sys = "{{[INPUT]}}\nhola\n{{[OUTPUT]}}\n"
        adapted, stops = hw.adapt_prompt_for_chatml(p_no_sys, enable_thinking=False)
        self.assertEqual(
            adapted,
            "<|im_start|>user\nhola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(stops, ["<|im_end|>", "<|endoftext|>"])

        p_with_sys = (
            "Eres un asistente util.\n"
            "{{[INPUT]}}\nhola\n"
            "{{[OUTPUT]}}\nhola!\n"
            "{{[INPUT]}}\ncomo estas?\n"
            "{{[OUTPUT]}}\n"
        )
        adapted_sys, _ = hw.adapt_prompt_for_chatml(p_with_sys, enable_thinking=True)
        self.assertEqual(
            adapted_sys,
            "<|im_start|>system\nEres un asistente util.<|im_end|>\n"
            "<|im_start|>user\nhola<|im_end|>\n"
            "<|im_start|>assistant\nhola!<|im_end|>\n"
            "<|im_start|>user\ncomo estas?<|im_end|>\n"
            "<|im_start|>assistant\n",
        )

    def test_chatml_transcript_own_line_and_colon_headers(self) -> None:
        p_lines = "  User\nhola quien sos\n\tKoboldAI\n"
        adapted_lines, _ = hw.adapt_prompt_for_chatml(p_lines, enable_thinking=False)
        self.assertEqual(
            adapted_lines,
            "<|im_start|>user\nhola quien sos<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        p_colon = "User: hello\nKoboldAI:"
        adapted_colon, _ = hw.adapt_prompt_for_chatml(p_colon, enable_thinking=False)
        self.assertEqual(
            adapted_colon,
            "<|im_start|>user\nhello<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

    def test_chatml_generic_wrap_raw_mode_thinking_and_stop_cap(self) -> None:
        # Generic prompt in auto-chatml (--no-thinking default) + stop priority & cap at 4
        req, _ = hw.map_horde_job_to_completion(
            {
                "prompt": "  Tell me a joke.  ",
                "max_length": 64,
                "stop_sequence": ["\nUser:", "END", "STOP", "<|im_end|>", "EXTRA"],
            },
            worker_max_length=256,
            prompt_format="auto-chatml",
            enable_thinking=False,
        )
        self.assertEqual(
            req["prompt"],
            "<|im_start|>user\nTell me a joke.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
        self.assertEqual(
            req["stop"],
            ["<|im_end|>", "<|endoftext|>", "\nUser:", "END"],
        )

        # --thinking omits empty <think></think> prefill
        req_think, _ = hw.map_horde_job_to_completion(
            {"prompt": "2+2?", "max_length": 64},
            worker_max_length=256,
            prompt_format="auto-chatml",
            enable_thinking=True,
        )
        self.assertEqual(
            req_think["prompt"],
            "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n",
        )

        # --prompt-format raw keeps prompt and stops untouched
        req_raw, _ = hw.map_horde_job_to_completion(
            {"prompt": "Raw prompt", "max_length": 64, "stop_sequence": ["STOP"]},
            worker_max_length=256,
            prompt_format="raw",
            enable_thinking=False,
        )
        self.assertEqual(req_raw["prompt"], "Raw prompt")
        self.assertEqual(req_raw["stop"], ["STOP"])

        # Residual ChatML suffix cleanup
        self.assertEqual(
            hw.strip_residual_chatml_suffix("Hola mundo<|im_end|>"),
            "Hola mundo",
        )
        self.assertEqual(
            hw.strip_residual_chatml_suffix("Hola mundo<|endoftext|>\n"),
            "Hola mundo",
        )

        # CLI flags --prompt-format and --thinking
        parser = hw.build_arg_parser()
        health = hw.BackendHealth(model="m", max_seq=8192, max_slots=3)
        args = parser.parse_args(["--prompt-format", "raw", "--thinking"])
        cfg = hw.resolve_config(args, health)
        self.assertEqual(cfg.prompt_format, "raw")
        self.assertTrue(cfg.enable_thinking)


    def test_chatml_code_and_yaml_false_positives_stay_in_user_turn(self) -> None:
        # Fenced YAML with backticks containing User: and Assistant: must stay intact in one user turn
        yaml_fenced = (
            "Fix this YAML config:\n"
            "```yaml\n"
            "User: alice\n"
            "Assistant: bob\n"
            "```\n"
            "Explain the error."
        )
        adapted, _ = hw.adapt_prompt_for_chatml(yaml_fenced, enable_thinking=False)
        self.assertNotIn("<|im_start|>system\n", adapted)
        self.assertEqual(
            adapted,
            f"<|im_start|>user\n{yaml_fenced.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        # Fenced block with tildes (~~~) containing User: and Assistant:
        tilde_fenced = (
            "Review this snippet:\n"
            "~~~\n"
            "User: foo\n"
            "Assistant: bar\n"
            "~~~"
        )
        adapted_tilde, _ = hw.adapt_prompt_for_chatml(tilde_fenced, enable_thinking=False)
        self.assertNotIn("<|im_start|>system\n", adapted_tilde)
        self.assertEqual(
            adapted_tilde,
            f"<|im_start|>user\n{tilde_fenced.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        # Single User: line after preceding text/code -> NOT a chat transcript
        single_after_code = "Check this config:\nUser: alice"
        adapted_after, _ = hw.adapt_prompt_for_chatml(single_after_code, enable_thinking=False)
        self.assertNotIn("<|im_start|>system\n", adapted_after)
        self.assertEqual(
            adapted_after,
            f"<|im_start|>user\n{single_after_code}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        # Indented single User: line -> NOT a chat transcript
        indented_yaml = "  User: alice\n  role: admin"
        adapted_ind, _ = hw.adapt_prompt_for_chatml(indented_yaml, enable_thinking=False)
        self.assertEqual(
            adapted_ind,
            f"<|im_start|>user\n{indented_yaml.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        # Single Assistant: line on line 0 -> NOT a chat transcript
        only_assistant = "Assistant: bob"
        adapted_asst, _ = hw.adapt_prompt_for_chatml(only_assistant, enable_thinking=False)
        self.assertEqual(
            adapted_asst,
            "<|im_start|>user\nAssistant: bob<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

        # Single User: at col 0 on first non-empty line -> valid chat transcript
        valid_single = "\nUser: hello there"
        adapted_valid, _ = hw.adapt_prompt_for_chatml(valid_single, enable_thinking=False)
        self.assertEqual(
            adapted_valid,
            "<|im_start|>user\nhello there<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )

    def test_generate_completion_strips_chatml_suffix_only_in_auto_chatml(self) -> None:
        raw_text = "Hola mundo<|im_end|>"

        def fake_http(*_args, **_kwargs):
            return 200, {"choices": [{"text": raw_text}]}

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            cfg_chatml = hw.WorkerConfig(
                backend_url="http://127.0.0.1:8080",
                horde_url="https://aihorde.net",
                api_key="test-key",
                worker_name="w",
                horde_model="m",
                max_context_length=4096,
                max_length=256,
                threads=1,
                prompt_format="auto-chatml",
            )
            w_chatml = hw.HordeWorker(cfg_chatml)
            self.assertEqual(w_chatml.generate_completion({"prompt": "hi"}).text, "Hola mundo")

            cfg_raw = hw.WorkerConfig(
                backend_url="http://127.0.0.1:8080",
                horde_url="https://aihorde.net",
                api_key="test-key",
                worker_name="w",
                horde_model="m",
                max_context_length=4096,
                max_length=256,
                threads=1,
                prompt_format="raw",
            )
            w_raw = hw.HordeWorker(cfg_raw)
            self.assertEqual(w_raw.generate_completion({"prompt": "hi"}).text, raw_text)


    def test_process_job_logs_usage_telemetry_without_apikey_leak(self) -> None:
        secret = "SUPER_SECRET_TELEMETRY_KEY_999"
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key=secret,
            worker_name="telemetry-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_context_length=8192,
            max_length=256,
            threads=1,
            prompt_format="auto-chatml",
        )
        worker = hw.HordeWorker(cfg)

        def fake_http_with_usage(url: str, **_kwargs):
            if url.endswith("/v1/completions"):
                return 200, {
                    "choices": [{"text": "Respuesta de prueba<|im_end|>"}],
                    "usage": {"prompt_tokens": 1240, "completion_tokens": 180},
                }
            return 200, {"reward": 1.0}

        with unittest.mock.patch.object(
            hw, "http_json_request", side_effect=fake_http_with_usage
        ):
            with self.assertLogs(worker.log, level="INFO") as cm:
                worker._slot_sem.acquire()
                worker._process_job(
                    {"id": "job-tel-1", "payload": {"prompt": "hola", "max_length": 64}}
                )

        joined = "\n".join(cm.output)
        self.assertIn("Submitted job job-tel-1", joined)
        self.assertIn("prompt=1240t", joined)
        self.assertIn("gen=180t", joined)
        self.assertIn("chars=19", joined)
        self.assertIn("tok/s", joined)
        self.assertNotIn(secret, joined)

        # Fallback when backend omits usage
        def fake_http_no_usage(url: str, **_kwargs):
            if url.endswith("/v1/completions"):
                return 200, {"choices": [{"text": "Sin usage"}]}
            return 200, {"reward": 1.0}

        with unittest.mock.patch.object(
            hw, "http_json_request", side_effect=fake_http_no_usage
        ):
            with self.assertLogs(worker.log, level="INFO") as cm2:
                worker._slot_sem.acquire()
                worker._process_job(
                    {"id": "job-tel-2", "payload": {"prompt": "hola", "max_length": 64}}
                )

        joined2 = "\n".join(cm2.output)
        self.assertIn("Submitted job job-tel-2 (chars=9,", joined2)
        self.assertNotIn("prompt=", joined2)
        self.assertNotIn("tok/s", joined2)
        self.assertNotIn(secret, joined2)


    def test_chat_jobs_pop_payload_and_validation(self) -> None:
        cfg_both = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="test-key",
            worker_name="chat-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=512,
            max_context_length=8192,
            threads=3,
            chat_jobs=True,
            prompt_jobs=True,
        )
        pop_both = hw.build_pop_payload(cfg_both)
        self.assertTrue(pop_both["chat_jobs"])
        self.assertTrue(pop_both["prompt_jobs"])
        self.assertEqual(
            pop_both["chat_features"], ["seed", "tools", "prompt_overflow_refused"]
        )
        self.assertEqual(
            pop_both["chat_limits"], {"max_context_length": 8192, "max_length": 512}
        )
        self.assertEqual(pop_both["model_id"], "Nanbeige/Nanbeige4.3-3B")
        self.assertEqual(pop_both["image_transports"], [])

        # chat_jobs=True, prompt_jobs=False (chat-only mode)
        cfg_chat_only = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="test-key",
            worker_name="chat-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=512,
            max_context_length=8192,
            threads=3,
            chat_jobs=True,
            prompt_jobs=False,
        )
        pop_chat_only = hw.build_pop_payload(cfg_chat_only)
        self.assertTrue(pop_chat_only["chat_jobs"])
        self.assertFalse(pop_chat_only["prompt_jobs"])

        # chat_jobs=False -> classic text payload without chat fields
        cfg_text_only = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="test-key",
            worker_name="text-worker",
            horde_model="org/model:quant",
            max_length=512,
            max_context_length=8192,
            threads=3,
            chat_jobs=False,
            prompt_jobs=True,
        )
        pop_text = hw.build_pop_payload(cfg_text_only)
        for key in (
            "chat_jobs",
            "prompt_jobs",
            "chat_features",
            "chat_limits",
            "model_id",
            "image_transports",
        ):
            self.assertNotIn(key, pop_text)

        # ':' forbidden in model_id when chat_jobs=True
        cfg_bad_colon = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="test-key",
            worker_name="chat-worker",
            horde_model="org/model:q4",
            max_length=512,
            max_context_length=8192,
            threads=3,
            chat_jobs=True,
            prompt_jobs=True,
        )
        with self.assertRaises(ValueError):
            hw.build_pop_payload(cfg_bad_colon)

        parser = hw.build_arg_parser()
        health = hw.BackendHealth(model="Nanbeige/Nanbeige4.3-3B", max_seq=8192, max_slots=3)

        args_colon = parser.parse_args(["--horde-model", "org/model:q4", "--chat-jobs"])
        with self.assertRaises(ValueError):
            hw.resolve_config(args_colon, health)

        # Cannot disable both --chat-jobs and --prompt-jobs
        args_none = parser.parse_args(["--no-chat-jobs", "--no-prompt-jobs"])
        with self.assertRaises(ValueError):
            hw.resolve_config(args_none, health)

    def test_chat_job_full_cycle_multimodal_parts_and_tools(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-chat-key",
            worker_name="chat-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            enable_thinking=False,
            chat_jobs=True,
            prompt_jobs=True,
        )
        worker = hw.HordeWorker(cfg)
        captured: dict[str, object] = {}

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        chat_job = {
            "id": "chat-job-1",
            "chat": True,
            "model": "Nanbeige/Nanbeige4.3-3B",
            "payload": {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Hello "},
                            {"type": "text", "text": "world!"},
                        ],
                    },
                ],
                "tools": tools,
                "max_length": 500,
                "temperature": 0.6,
                "top_p": 0.9,
                "top_k": 40,
                "rep_pen": 1.05,
                "stop_sequence": ["A", "B", "C", "D", "E"],
                "seed": 42,
            },
        }

        def fake_http(url: str, *, method: str = "GET", payload=None, **_kwargs):
            if url.endswith("/v1/chat/completions"):
                captured["chat_req"] = payload
                return 200, {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "Hi there!"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 5},
                }
            if url.endswith("/api/v2/generate/text/submit"):
                captured["submit_req"] = payload
                return 200, {"reward": 1.0}
            raise AssertionError(f"Unexpected URL: {url}")

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            worker._slot_sem.acquire()
            worker._process_job(chat_job)

        chat_req = captured["chat_req"]
        self.assertEqual(chat_req["model"], "Nanbeige/Nanbeige4.3-3B")
        self.assertEqual(chat_req["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(chat_req["messages"][1], {"role": "user", "content": "Hello world!"})
        self.assertEqual(chat_req["tools"], tools)
        self.assertEqual(chat_req["max_tokens"], 256)
        self.assertAlmostEqual(chat_req["temperature"], 0.6)
        self.assertAlmostEqual(chat_req["top_p"], 0.9)
        self.assertEqual(chat_req["top_k"], 40)
        self.assertAlmostEqual(chat_req["repetition_penalty"], 1.05)
        self.assertEqual(chat_req["stop"], ["A", "B", "C", "D"])
        self.assertEqual(chat_req["seed"], 42)
        self.assertFalse(chat_req["enable_thinking"])
        self.assertFalse(chat_req["stream"])

        submit_req = captured["submit_req"]
        self.assertEqual(submit_req["id"], "chat-job-1")
        self.assertEqual(submit_req["state"], "ok")
        self.assertEqual(submit_req["message"], {"role": "assistant", "content": "Hi there!"})
        self.assertEqual(submit_req["finish_reason"], "stop")
        self.assertEqual(submit_req["model_id"], "Nanbeige/Nanbeige4.3-3B")
        self.assertEqual(submit_req["prompt_tokens"], 32)
        self.assertEqual(submit_req["completion_tokens"], 5)
        self.assertNotIn("generation", submit_req)
        self.assertEqual(worker.completed_jobs, 1)

    def test_chat_job_tool_calls_finish_reason(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-chat-key",
            worker_name="chat-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
        )
        worker = hw.HordeWorker(cfg)
        captured: dict[str, object] = {}

        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\":\"Medellin\"}"},
            }
        ]
        chat_job = {
            "id": "chat-job-tools",
            "chat": True,
            "payload": {
                "messages": [{"role": "user", "content": "Weather in Medellin?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        }

        def fake_http(url: str, *, payload=None, **_kwargs):
            if url.endswith("/v1/chat/completions"):
                return 200, {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": tool_calls,
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 18},
                }
            if url.endswith("/api/v2/generate/text/submit"):
                captured["submit_req"] = payload
                return 200, {"reward": 1.0}
            raise AssertionError(f"Unexpected URL: {url}")

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            worker._slot_sem.acquire()
            worker._process_job(chat_job)

        submit_req = captured["submit_req"]
        self.assertEqual(submit_req["state"], "ok")
        self.assertEqual(submit_req["finish_reason"], "tool_calls")
        self.assertEqual(submit_req["message"]["tool_calls"], tool_calls)
        self.assertEqual(submit_req["model_id"], "Nanbeige/Nanbeige4.3-3B")
        self.assertNotIn("generation", submit_req)

    def test_chat_job_prompt_overflow_submits_faulted_reason(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-chat-key",
            worker_name="chat-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=128,
            threads=1,
        )
        worker = hw.HordeWorker(cfg)
        submits: list[dict[str, object]] = []

        # Case 1: Pre-check conservative overflow (never calls /v1/chat/completions)
        huge_job = {
            "id": "chat-overflow-pre",
            "chat": True,
            "model": "Nanbeige/Nanbeige4.3-3B",
            "payload": {
                "messages": [{"role": "user", "content": "x" * 1000}],
            },
        }

        def fake_http_pre(url: str, *, payload=None, **_kwargs):
            if url.endswith("/v1/chat/completions"):
                raise AssertionError("Should not call backend when pre-check overflows")
            submits.append(payload)
            return 200, {}

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http_pre):
            worker._slot_sem.acquire()
            worker._process_job(huge_job)

        self.assertEqual(len(submits), 1)
        self.assertEqual(
            submits[0],
            {
                "id": "chat-overflow-pre",
                "state": "faulted",
                "model_id": "Nanbeige/Nanbeige4.3-3B",
                "fault_reason": "prompt_overflow",
            },
        )
        self.assertNotIn("message", submits[0])
        self.assertNotIn("generation", submits[0])

        # Case 2: Backend HTTP 400 context exceeded
        job_400 = {
            "id": "chat-overflow-400",
            "chat": True,
            "payload": {"messages": [{"role": "user", "content": "short"}]},
        }

        def fake_http_400(url: str, *, payload=None, **_kwargs):
            if url.endswith("/v1/chat/completions"):
                raise RuntimeError("HTTP 400 from http://127.0.0.1:8080/v1/chat/completions: prompt exceeds max_seq context")
            submits.append(payload)
            return 200, {}

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http_400):
            worker._slot_sem.acquire()
            worker._process_job(job_400)

        self.assertEqual(len(submits), 2)
        self.assertEqual(submits[1]["id"], "chat-overflow-400")
        self.assertEqual(submits[1]["state"], "faulted")
        self.assertEqual(submits[1]["fault_reason"], "prompt_overflow")
        self.assertEqual(submits[1]["model_id"], "Nanbeige/Nanbeige4.3-3B")
        self.assertNotIn("message", submits[1])
        self.assertNotIn("generation", submits[1])

        # Case 3: Backend returns usage.prompt_tokens > max_context_length
        job_usage = {
            "id": "chat-overflow-usage",
            "chat": True,
            "payload": {"messages": [{"role": "user", "content": "short"}]},
        }

        def fake_http_usage(url: str, *, payload=None, **_kwargs):
            if url.endswith("/v1/chat/completions"):
                return 200, {
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 5},
                }
            submits.append(payload)
            return 200, {}

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http_usage):
            worker._slot_sem.acquire()
            worker._process_job(job_usage)

        self.assertEqual(len(submits), 3)
        self.assertEqual(submits[2]["id"], "chat-overflow-usage")
        self.assertEqual(submits[2]["state"], "faulted")
        self.assertEqual(submits[2]["fault_reason"], "prompt_overflow")
        self.assertNotIn("message", submits[2])
        self.assertNotIn("generation", submits[2])
        self.assertEqual(worker.faulted_jobs, 3)


    def test_stream_progress_sse_throttling_flush_and_submit(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-stream-key",
            worker_name="stream-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=1.0,
        )
        worker = hw.HordeWorker(cfg)

        sse_lines = [
            b": keepalive\n",
            b"\n",
            b'data: {"choices":[{"delta":{"reasoning_content":"Think 1."}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":" Think 2."}}]}\n',
            b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"world!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":42,"completion_tokens":12}}\n',
            b"data: [DONE]\n",
        ]

        # Deterministic monotonic clock:
        # t0=100.0, last_progress_ts=100.0
        # chunk 1: 100.2 (throttled: 0.2 < 1.0)
        # chunk 2: 101.2 (>= 1.0 -> post seq=1, update last_progress_ts=101.2)
        # chunk 3: 101.5 (throttled: 0.3 < 1.0)
        # chunk 4: 101.8 (throttled: 0.6 < 1.0 -> CANNOT post in-loop; MUST wait for forced post-[DONE] flush)
        # post-[DONE] forced flush: 101.9 -> post seq=2, update last_progress_ts=101.9
        # elapsed: 102.0
        clock_values = iter([100.0, 100.0, 100.2, 101.2, 101.2, 101.5, 101.8, 101.9, 101.9, 102.0, 102.0])
        done_seen = False

        class FakeResp:
            def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                self._lines = list(lines)
                self._body = body
                self.status = 200
                self.closed = False

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                self.closed = True
                return False

            def __iter__(self):
                nonlocal done_seen
                for ln in self._lines:
                    if b"[DONE]" in ln:
                        done_seen = True
                    yield ln

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        progress_calls: list[dict[str, object]] = []
        progress_after_done: list[bool] = []
        submit_calls: list[dict[str, object]] = []
        backend_reqs: list[dict[str, object]] = []

        def fake_urlopen(req, timeout=None):
            url = req.full_url
            body = json.loads(req.data.decode("utf-8")) if req.data else {}
            if url.endswith("/v1/chat/completions"):
                self.assertEqual(req.get_header("Accept"), "text/event-stream")
                backend_reqs.append(body)
                return FakeResp(sse_lines)
            if url.endswith("/api/v2/generate/text/progress"):
                self.assertEqual(req.get_header("Apikey"), "secret-stream-key")
                self.assertEqual(req.get_header("Client-agent"), hw.CLIENT_AGENT)
                self.assertEqual(req.get_header("User-agent"), hw.CLIENT_AGENT)
                self.assertEqual(req.get_header("Content-type"), "application/json")
                self.assertEqual(req.get_header("Accept"), "application/json")
                progress_calls.append(body)
                progress_after_done.append(done_seen)
                return FakeResp([], b'{"cancelled": false}')
            if url.endswith("/api/v2/generate/text/submit"):
                submit_calls.append(body)
                return FakeResp([], b'{"reward": 1.0}')
            raise AssertionError(f"Unexpected URL: {url}")

        job = {
            "id": "stream-job-1",
            "chat": True,
            "model": "Nanbeige/Nanbeige4.3-3B",
            "payload": {
                "messages": [{"role": "user", "content": "Say hello"}],
                "stream_progress": True,
            },
        }

        with (
            unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            unittest.mock.patch.object(hw.time, "monotonic", side_effect=lambda: next(clock_values)),
            self.assertLogs(worker.log, level="INFO") as cm,
        ):
            worker._slot_sem.acquire()
            worker._process_job(job)

        self.assertEqual(len(backend_reqs), 1)
        self.assertTrue(backend_reqs[0]["stream"])

        # seq=1 posted in-loop (before [DONE]), seq=2 posted ONLY by forced post-[DONE] flush
        self.assertEqual(progress_after_done, [False, True])
        self.assertEqual(
            progress_calls,
            [
                {
                    "id": "stream-job-1",
                    "seq": 1,
                    "delta": {"reasoning_content": "Think 1. Think 2."},
                },
                {
                    "id": "stream-job-1",
                    "seq": 2,
                    "delta": {"content": "Hello world!"},
                },
            ],
        )

        self.assertEqual(len(submit_calls), 1)
        sub = submit_calls[0]
        self.assertEqual(sub["id"], "stream-job-1")
        self.assertEqual(sub["state"], "ok")
        self.assertEqual(sub["finish_reason"], "stop")
        self.assertEqual(sub["prompt_tokens"], 42)
        self.assertEqual(sub["completion_tokens"], 12)
        self.assertEqual(
            sub["message"],
            {
                "role": "assistant",
                "content": "Hello world!",
                "reasoning_content": "Think 1. Think 2.",
            },
        )
        self.assertNotIn("generation", sub)
        self.assertIn("progress=2", "\n".join(cm.output))
        self.assertEqual(worker.completed_jobs, 1)

    def test_stream_progress_false_or_absent_uses_non_streaming_route(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
        )
        worker = hw.HordeWorker(cfg)
        seen_urls: list[str] = []
        seen_streams: list[bool] = []

        def fake_http(url: str, *, payload=None, **_kwargs):
            seen_urls.append(url)
            if url.endswith("/v1/chat/completions"):
                seen_streams.append(bool(payload.get("stream")))
                return 200, {
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            return 200, {"reward": 1.0}

        with unittest.mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            for sp_val in (False, None):
                payload = {"messages": [{"role": "user", "content": "hi"}]}
                if sp_val is not None:
                    payload["stream_progress"] = sp_val
                worker._slot_sem.acquire()
                worker._process_job({"id": f"job-ns-{sp_val}", "chat": True, "payload": payload})

        self.assertEqual(seen_streams, [False, False])
        self.assertFalse(any(u.endswith("/progress") for u in seen_urls))
        self.assertEqual(worker.completed_jobs, 2)

    def test_stream_progress_cancelled_200_stops_stream_and_skips_submit(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        lines_yielded = 0
        resp_closed = False

        class TrackingSSEResp:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                nonlocal resp_closed
                resp_closed = True
                return False

            def __iter__(self):
                nonlocal lines_yielded
                for ln in (
                    b'data: {"choices":[{"delta":{"content":"Part 1"}}]}\n',
                    b'data: {"choices":[{"delta":{"content":"Part 2"}}]}\n',
                    b'data: {"choices":[{"delta":{"content":"Part 3"}}]}\n',
                    b"data: [DONE]\n",
                ):
                    lines_yielded += 1
                    yield ln

        class FakeOkResp:
            def __init__(self, body: bytes) -> None:
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        submit_called = False

        def fake_urlopen(req, timeout=None):
            nonlocal submit_called
            if req.full_url.endswith("/v1/chat/completions"):
                return TrackingSSEResp()
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                return FakeOkResp(b'{"cancelled": true}')
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submit_called = True
                return FakeOkResp(b"{}")
            raise AssertionError(req.full_url)

        with (
            unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            self.assertLogs(worker.log, level="INFO") as cm,
        ):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-cancel-200",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream_progress": True,
                    },
                }
            )

        self.assertEqual(lines_yielded, 1)
        self.assertTrue(resp_closed)
        self.assertFalse(submit_called)
        self.assertEqual(worker.completed_jobs, 0)
        self.assertEqual(worker.faulted_jobs, 0)
        self.assertIn("cancelled", "\n".join(cm.output).lower())

    def test_stream_progress_404_chat_job_aborted_stops_stream_and_skips_submit(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        lines_yielded = 0
        resp_closed = False
        submit_called = False

        class TrackingSSEResp:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                nonlocal resp_closed
                resp_closed = True
                return False

            def __iter__(self):
                nonlocal lines_yielded
                for ln in (
                    b'data: {"choices":[{"delta":{"content":"First"}}]}\n',
                    b'data: {"choices":[{"delta":{"content":"Second"}}]}\n',
                    b"data: [DONE]\n",
                ):
                    lines_yielded += 1
                    yield ln

        class FakeSubmitResp:
            def __init__(self, body: bytes = b"{}") -> None:
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        def fake_urlopen(req, timeout=None):
            nonlocal submit_called
            if req.full_url.endswith("/v1/chat/completions"):
                return TrackingSSEResp()
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                raise urllib.error.HTTPError(
                    req.full_url,
                    404,
                    "Not Found",
                    hdrs={},
                    fp=io.BytesIO(b'{"rc":"ChatJobAborted","message":"aborted"}'),
                )
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submit_called = True
                return FakeSubmitResp()
            raise AssertionError(req.full_url)

        with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-aborted-404",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream_progress": True,
                    },
                }
            )

        self.assertEqual(lines_yielded, 1)
        self.assertTrue(resp_closed)
        self.assertFalse(submit_called)
        self.assertEqual(worker.completed_jobs, 0)
        self.assertEqual(worker.faulted_jobs, 0)

    def test_stream_progress_not_streaming_404_and_413_degrade_to_submit(self) -> None:
        for err_status, err_rc in (
            (404, "ChatProgressNotStreaming"),
            (413, "ChatProgressCapReached"),
        ):
            cfg = hw.WorkerConfig(
                backend_url="http://127.0.0.1:8080",
                horde_url="https://aihorde.net",
                api_key="secret-key",
                worker_name="w",
                horde_model="Nanbeige/Nanbeige4.3-3B",
                max_length=256,
                max_context_length=8192,
                threads=1,
                progress_interval=0.0,
            )
            worker = hw.HordeWorker(cfg)
            progress_count = 0
            submits: list[dict[str, object]] = []

            class FakeResp:
                def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                    self._lines = lines
                    self._body = body
                    self.status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    return False

                def __iter__(self):
                    return iter(self._lines)

                def getcode(self) -> int:
                    return self.status

                def read(self) -> bytes:
                    return self._body

            def fake_urlopen(req, timeout=None):
                nonlocal progress_count
                if req.full_url.endswith("/v1/chat/completions"):
                    return FakeResp(
                        [
                            b'data: {"choices":[{"delta":{"content":"A"}}]}\n',
                            b'data: {"choices":[{"delta":{"content":"B"}}]}\n',
                            b'data: {"choices":[{"delta":{"content":"C"},"finish_reason":"stop"}]}\n',
                            b"data: [DONE]\n",
                        ]
                    )
                if req.full_url.endswith("/api/v2/generate/text/progress"):
                    progress_count += 1
                    raise urllib.error.HTTPError(
                        req.full_url,
                        err_status,
                        "Error",
                        hdrs={},
                        fp=io.BytesIO(json.dumps({"rc": err_rc}).encode("utf-8")),
                    )
                if req.full_url.endswith("/api/v2/generate/text/submit"):
                    submits.append(json.loads(req.data.decode("utf-8")))
                    return FakeResp([], b'{"reward": 1.0}')
                raise AssertionError(req.full_url)

            with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
                worker._slot_sem.acquire()
                worker._process_job(
                    {
                        "id": f"job-degrade-{err_status}",
                        "chat": True,
                        "payload": {
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream_progress": True,
                        },
                    }
                )

            self.assertEqual(progress_count, 1)
            self.assertEqual(len(submits), 1)
            self.assertEqual(submits[0]["state"], "ok")
            self.assertEqual(submits[0]["message"]["content"], "ABC")
            self.assertEqual(worker.completed_jobs, 1)

    def test_stream_progress_503_and_network_error_retry_same_seq_then_degrade(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        progress_attempts: list[dict[str, object]] = []
        submits: list[dict[str, object]] = []

        class FakeResp:
            def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                self._lines = lines
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def __iter__(self):
                return iter(self._lines)

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        # First call returns 503, retry returns URLError -> disables progress cleanly and still submits!
        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/v1/chat/completions"):
                return FakeResp(
                    [
                        b'data: {"choices":[{"delta":{"content":"Chunk1"}}]}\n',
                        b'data: {"choices":[{"delta":{"content":"Chunk2"},"finish_reason":"stop"}]}\n',
                        b"data: [DONE]\n",
                    ]
                )
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                progress_attempts.append(json.loads(req.data.decode("utf-8")))
                if len(progress_attempts) == 1:
                    raise urllib.error.HTTPError(
                        req.full_url,
                        503,
                        "Service Unavailable",
                        hdrs={},
                        fp=io.BytesIO(b"busy"),
                    )
                raise urllib.error.URLError("connection reset")
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submits.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"reward": 1.0}')
            raise AssertionError(req.full_url)

        with (
            unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
            unittest.mock.patch.object(hw.time, "sleep", return_value=None),
        ):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-503-retry",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream_progress": True,
                    },
                }
            )

        # Exactly 2 attempts (initial + 1 retry) with identical seq=1 and delta, then disabled
        self.assertEqual(len(progress_attempts), 2)
        self.assertEqual(progress_attempts[0], progress_attempts[1])
        self.assertEqual(progress_attempts[0]["seq"], 1)
        self.assertEqual(progress_attempts[0]["delta"], {"content": "Chunk1"})
        self.assertEqual(len(submits), 1)
        self.assertEqual(submits[0]["state"], "ok")
        self.assertEqual(submits[0]["message"]["content"], "Chunk1Chunk2")
        self.assertEqual(worker.completed_jobs, 1)
        self.assertEqual(worker.faulted_jobs, 0)

    def test_stream_progress_tool_calls_never_sent_in_progress_and_assembled_in_submit(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        progress_calls: list[dict[str, object]] = []
        submits: list[dict[str, object]] = []

        class FakeResp:
            def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                self._lines = lines
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def __iter__(self):
                return iter(self._lines)

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        sse_lines = [
            b"data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_9",
                                        "type": "function",
                                        "function": {
                                            "name": "get_",
                                            "arguments": '{"city":',
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            + b"\n",
            b"data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {
                                            "name": "weather",
                                            "arguments": '"Bello"}',
                                        },
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 14},
                }
            ).encode("utf-8")
            + b"\n",
            b"data: [DONE]\n",
        ]

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/v1/chat/completions"):
                return FakeResp(sse_lines)
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                progress_calls.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"cancelled": false}')
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submits.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"reward": 1.0}')
            raise AssertionError(req.full_url)

        with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-stream-tools",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "Weather in Bello?"}],
                        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                        "stream_progress": True,
                    },
                }
            )

        # No text/reasoning delta -> /progress must NEVER be called with empty delta or tool_calls
        self.assertEqual(progress_calls, [])
        self.assertEqual(len(submits), 1)
        sub = submits[0]
        self.assertEqual(sub["state"], "ok")
        self.assertEqual(sub["finish_reason"], "tool_calls")
        self.assertEqual(
            sub["message"]["tool_calls"],
            [
                {
                    "id": "call_9",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Bello"}',
                    },
                }
            ],
        )

    def test_stream_progress_prompt_overflow_submits_faulted_reason(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=128,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        submits: list[dict[str, object]] = []

        class FakeResp:
            def __init__(self, body: bytes = b"{}") -> None:
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/v1/chat/completions"):
                raise urllib.error.HTTPError(
                    req.full_url,
                    400,
                    "Bad Request",
                    hdrs={},
                    fp=io.BytesIO(b'{"error":"prompt exceeds max_seq context length"}'),
                )
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submits.append(json.loads(req.data.decode("utf-8")))
                return FakeResp()
            raise AssertionError(req.full_url)

        with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-stream-overflow",
                    "chat": True,
                    "model": "Nanbeige/Nanbeige4.3-3B",
                    "payload": {
                        "messages": [{"role": "user", "content": "too many tokens"}],
                        "stream_progress": True,
                    },
                }
            )

        self.assertEqual(len(submits), 1)
        self.assertEqual(
            submits[0],
            {
                "id": "job-stream-overflow",
                "state": "faulted",
                "model_id": "Nanbeige/Nanbeige4.3-3B",
                "fault_reason": "prompt_overflow",
            },
        )
        self.assertEqual(worker.faulted_jobs, 1)


    def test_stream_progress_mixed_reasoning_content_and_tool_calls(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        progress_calls: list[dict[str, object]] = []
        submits: list[dict[str, object]] = []

        class FakeResp:
            def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                self._lines = lines
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def __iter__(self):
                return iter(self._lines)

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        sse_lines = [
            b"data: "
            + json.dumps({"choices": [{"delta": {"reasoning_content": "Need weather."}}]}).encode("utf-8")
            + b"\n",
            b"data: "
            + json.dumps({"choices": [{"delta": {"content": "Checking..."}}]}).encode("utf-8")
            + b"\n",
            b"data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_mix_1",
                                        "type": "function",
                                        "function": {"name": "get_", "arguments": '{"city":'},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            + b"\n",
            b"data: "
            + json.dumps(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"name": "weather", "arguments": '"Bello"}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20},
                }
            ).encode("utf-8")
            + b"\n",
            b"data: [DONE]\n",
        ]

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/v1/chat/completions"):
                return FakeResp(sse_lines)
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                progress_calls.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"cancelled": false}')
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submits.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"reward": 1.0}')
            raise AssertionError(req.full_url)

        with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-mixed-tools",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "Weather?"}],
                        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                        "stream_progress": True,
                    },
                }
            )

        self.assertEqual(
            progress_calls,
            [
                {"id": "job-mixed-tools", "seq": 1, "delta": {"reasoning_content": "Need weather."}},
                {"id": "job-mixed-tools", "seq": 2, "delta": {"content": "Checking..."}},
            ],
        )
        for pc in progress_calls:
            self.assertNotIn("tool_calls", pc["delta"])
            self.assertTrue(bool(pc["delta"]))

        self.assertEqual(len(submits), 1)
        sub = submits[0]
        self.assertEqual(sub["state"], "ok")
        self.assertEqual(sub["finish_reason"], "tool_calls")
        self.assertEqual(sub["message"]["reasoning_content"], "Need weather.")
        self.assertEqual(sub["message"]["content"], "Checking...")
        self.assertEqual(
            sub["message"]["tool_calls"],
            [
                {
                    "id": "call_mix_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Bello"}'},
                }
            ],
        )

    def test_stream_progress_final_chunk_empty_choices_with_usage(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-key",
            worker_name="w",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=256,
            max_context_length=8192,
            threads=1,
            progress_interval=0.0,
        )
        worker = hw.HordeWorker(cfg)
        progress_calls: list[dict[str, object]] = []
        submits: list[dict[str, object]] = []

        class FakeResp:
            def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                self._lines = lines
                self._body = body
                self.status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return False

            def __iter__(self):
                return iter(self._lines)

            def getcode(self) -> int:
                return self.status

            def read(self) -> bytes:
                return self._body

        sse_lines = [
            b'data: {"choices":[{"delta":{"content":"Done."},"finish_reason":"stop"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":77,"completion_tokens":19}}\n',
            b"data: [DONE]\n",
        ]

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/v1/chat/completions"):
                return FakeResp(sse_lines)
            if req.full_url.endswith("/api/v2/generate/text/progress"):
                progress_calls.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"cancelled": false}')
            if req.full_url.endswith("/api/v2/generate/text/submit"):
                submits.append(json.loads(req.data.decode("utf-8")))
                return FakeResp([], b'{"reward": 1.0}')
            raise AssertionError(req.full_url)

        with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-empty-choices-usage",
                    "chat": True,
                    "payload": {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream_progress": True,
                    },
                }
            )

        self.assertEqual(
            progress_calls,
            [{"id": "job-empty-choices-usage", "seq": 1, "delta": {"content": "Done."}}],
        )
        self.assertEqual(len(submits), 1)
        self.assertEqual(submits[0]["prompt_tokens"], 77)
        self.assertEqual(submits[0]["completion_tokens"], 19)
        self.assertEqual(submits[0]["message"]["content"], "Done.")
        self.assertEqual(worker.completed_jobs, 1)

    def test_stream_progress_cancelled_during_final_forced_flush_skips_submit(self) -> None:
        for mode in ("200_cancelled", "404_aborted"):
            cfg = hw.WorkerConfig(
                backend_url="http://127.0.0.1:8080",
                horde_url="https://aihorde.net",
                api_key="secret-key",
                worker_name="w",
                horde_model="Nanbeige/Nanbeige4.3-3B",
                max_length=256,
                max_context_length=8192,
                threads=1,
                progress_interval=10.0,
            )
            worker = hw.HordeWorker(cfg)
            done_seen = False
            progress_on_flush = False
            submit_called = False

            class FakeResp:
                def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                    self._lines = lines
                    self._body = body
                    self.status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    return False

                def __iter__(self):
                    nonlocal done_seen
                    for ln in self._lines:
                        if b"[DONE]" in ln:
                            done_seen = True
                        yield ln

                def getcode(self) -> int:
                    return self.status

                def read(self) -> bytes:
                    return self._body

            sse_lines = [
                b'data: {"choices":[{"delta":{"content":"Buffered text"},"finish_reason":"stop"}]}\n',
                b"data: [DONE]\n",
            ]

            def fake_urlopen(req, timeout=None):
                nonlocal progress_on_flush, submit_called
                if req.full_url.endswith("/v1/chat/completions"):
                    return FakeResp(sse_lines)
                if req.full_url.endswith("/api/v2/generate/text/progress"):
                    progress_on_flush = done_seen
                    if mode == "200_cancelled":
                        return FakeResp([], b'{"cancelled": true}')
                    raise urllib.error.HTTPError(
                        req.full_url,
                        404,
                        "Not Found",
                        hdrs={},
                        fp=io.BytesIO(b'{"rc":"ChatJobAborted"}'),
                    )
                if req.full_url.endswith("/api/v2/generate/text/submit"):
                    submit_called = True
                    return FakeResp([], b"{}")
                raise AssertionError(req.full_url)

            with unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
                worker._slot_sem.acquire()
                worker._process_job(
                    {
                        "id": f"job-final-cancel-{mode}",
                        "chat": True,
                        "payload": {
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream_progress": True,
                        },
                    }
                )

            self.assertTrue(progress_on_flush)
            self.assertFalse(submit_called)
            self.assertEqual(worker.completed_jobs, 0)
            self.assertEqual(worker.faulted_jobs, 0)

    def test_stream_progress_transient_retry_succeeds_and_advances_seq(self) -> None:
        for err_kind in ("503", "urlerror"):
            cfg = hw.WorkerConfig(
                backend_url="http://127.0.0.1:8080",
                horde_url="https://aihorde.net",
                api_key="secret-key",
                worker_name="w",
                horde_model="Nanbeige/Nanbeige4.3-3B",
                max_length=256,
                max_context_length=8192,
                threads=1,
                progress_interval=0.0,
            )
            worker = hw.HordeWorker(cfg)
            progress_attempts: list[dict[str, object]] = []
            submits: list[dict[str, object]] = []

            class FakeResp:
                def __init__(self, lines: list[bytes], body: bytes = b"") -> None:
                    self._lines = lines
                    self._body = body
                    self.status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *_exc):
                    return False

                def __iter__(self):
                    return iter(self._lines)

                def getcode(self) -> int:
                    return self.status

                def read(self) -> bytes:
                    return self._body

            def fake_urlopen(req, timeout=None):
                if req.full_url.endswith("/v1/chat/completions"):
                    return FakeResp(
                        [
                            b'data: {"choices":[{"delta":{"content":"First "}}]}\n',
                            b'data: {"choices":[{"delta":{"content":"Second"},"finish_reason":"stop"}]}\n',
                            b"data: [DONE]\n",
                        ]
                    )
                if req.full_url.endswith("/api/v2/generate/text/progress"):
                    payload = json.loads(req.data.decode("utf-8"))
                    progress_attempts.append(payload)
                    if len(progress_attempts) == 1:
                        if err_kind == "503":
                            raise urllib.error.HTTPError(
                                req.full_url,
                                503,
                                "Service Unavailable",
                                hdrs={},
                                fp=io.BytesIO(b"busy"),
                            )
                        raise urllib.error.URLError("temporary reset")
                    return FakeResp([], b'{"cancelled": false}')
                if req.full_url.endswith("/api/v2/generate/text/submit"):
                    submits.append(json.loads(req.data.decode("utf-8")))
                    return FakeResp([], b'{"reward": 1.0}')
                raise AssertionError(req.full_url)

            with (
                unittest.mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen),
                unittest.mock.patch.object(hw.time, "sleep", return_value=None),
            ):
                worker._slot_sem.acquire()
                worker._process_job(
                    {
                        "id": f"job-retry-ok-{err_kind}",
                        "chat": True,
                        "payload": {
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream_progress": True,
                        },
                    }
                )

            # Attempt 1 (failed) + Attempt 2 (retry succeeded, same seq=1 & delta) + Attempt 3 (seq=2)
            self.assertEqual(len(progress_attempts), 3)
            self.assertEqual(progress_attempts[0], progress_attempts[1])
            self.assertEqual(progress_attempts[0]["seq"], 1)
            self.assertEqual(progress_attempts[0]["delta"], {"content": "First "})
            self.assertEqual(progress_attempts[2]["seq"], 2)
            self.assertEqual(progress_attempts[2]["delta"], {"content": "Second"})
            self.assertEqual(len(submits), 1)
            self.assertEqual(submits[0]["message"]["content"], "First Second")
            self.assertEqual(worker.completed_jobs, 1)

    def test_truncate_prompt_left_boundaries_and_edge_cases(self) -> None:
        # Empty prompt and no-op when already within target_chars
        self.assertEqual(hw.truncate_prompt_left("", 100), "")
        self.assertEqual(hw.truncate_prompt_left("", 0), "")
        self.assertEqual(hw.truncate_prompt_left("short prompt", 100), "short prompt")
        self.assertEqual(hw.truncate_prompt_left("exact", 5), "exact")

        # target_chars <= 0 never returns empty for non-empty prompt
        self.assertEqual(hw.truncate_prompt_left("abcdef", 0), "f")
        self.assertEqual(hw.truncate_prompt_left("abcdef", -10), "f")

        # Clean snap on newline inside snap_window (target_chars=48 -> snap_window=4, '\n' at idx 3)
        prompt_nl = ("A" * 50) + "halfword\nSecond line content here that is kept intact"
        res_nl = hw.truncate_prompt_left(prompt_nl, 48)
        self.assertTrue(res_nl.startswith("Second line content"))
        self.assertLessEqual(len(res_nl), 48)

        # Clean snap on space when no newline in snap_window (target_chars=44 -> snap_window=4, ' ' at idx 3)
        prompt_sp = ("X" * 40) + "brokenword clean start of the remaining prompt text"
        res_sp = hw.truncate_prompt_left(prompt_sp, 44)
        self.assertTrue(res_sp.startswith("clean start"))
        self.assertLessEqual(len(res_sp), 44)

        # No spaces or newlines -> returns exact tail
        no_ws = "a" * 100 + "Z" * 20
        res_no_ws = hw.truncate_prompt_left(no_ws, 30)
        self.assertEqual(res_no_ws, no_ws[-30:])
        self.assertEqual(len(res_no_ws), 30)

        # target_chars=1 never returns empty, even if last char is space or newline
        self.assertEqual(hw.truncate_prompt_left("hello world", 1), "d")
        self.assertEqual(hw.truncate_prompt_left("hello ", 1), " ")
        self.assertEqual(hw.truncate_prompt_left("hello\n", 1), "\n")

        # Trailing whitespace after delimiter falls back to non-empty tail
        self.assertEqual(hw.truncate_prompt_left("prefix   ", 3), "   ")

    def test_legacy_completion_overflow_pretrim_and_adaptive_retry_preserves_chatml(self) -> None:
        # max_context_length=64 -> pretrim=384 chars, retry_jump=192 chars
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-trunc-key",
            worker_name="trunc-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=64,
            threads=1,
            prompt_format="auto-chatml",
            enable_thinking=False,
        )
        logger, log_buf = self._make_logger("secret-trunc-key")
        worker = hw.HordeWorker(cfg, logger=logger)

        # Huge prompt (1200+ chars) with lines so pre-trim + adaptive retries both trigger
        lines = [f"Line {i:03d}: some roleplay context words here." for i in range(40)]
        raw_prompt = "\n".join(lines) + "\nFinal user question?"
        original_payload = {
            "prompt": raw_prompt,
            "max_length": 32,
            "seed": 12345,
        }
        payload_snapshot = dict(original_payload)

        seen_prompts: list[str] = []
        submits: list[dict[str, Any]] = []

        def fake_http(url: str, *, payload=None, **_kwargs):
            if url.endswith("/v1/completions"):
                prompt_sent = payload["prompt"]
                seen_prompts.append(prompt_sent)
                # Verify auto-chatml wrapper is intact on every attempt
                self.assertIn("<|im_start|>user\n", prompt_sent)
                self.assertIn(
                    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    prompt_sent,
                )
                # Succeed only once inner prompt is <= 120 chars (wrapped <= 200)
                if len(prompt_sent) > 200:
                    raise RuntimeError(
                        "HTTP 400 from http://127.0.0.1:8080/v1/completions: prompt exceeds max_seq context"
                    )
                return 200, {
                    "choices": [{"text": "Recovered answer!<|im_end|>"}],
                    "usage": {"prompt_tokens": 40, "completion_tokens": 5},
                }
            if url.endswith("/api/v2/generate/text/submit"):
                submits.append(payload)
                return 200, {"reward": 1.0}
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            worker._slot_sem.acquire()
            worker._process_job({"id": "job-overflow-ok", "payload": original_payload})

        # Original job_payload was not mutated
        self.assertEqual(original_payload, payload_snapshot)

        # Pre-trim reduced first attempt well below original len(raw_prompt)
        self.assertGreaterEqual(len(seen_prompts), 3)
        self.assertLess(len(seen_prompts[0]), len(raw_prompt))
        # Each subsequent attempt strictly shrunk the prompt
        for prev_p, next_p in zip(seen_prompts, seen_prompts[1:]):
            self.assertLess(len(next_p), len(prev_p))
        # Tail of the user prompt is preserved
        self.assertIn("Final user question?", seen_prompts[-1])

        # Submitted as state="ok" with 0 faulted jobs
        self.assertEqual(len(submits), 1)
        self.assertEqual(submits[0]["id"], "job-overflow-ok")
        self.assertEqual(submits[0]["state"], "ok")
        self.assertEqual(submits[0]["generation"], "Recovered answer!")
        self.assertEqual(submits[0]["seed"], "12345")
        self.assertEqual(worker.completed_jobs, 1)
        self.assertEqual(worker.faulted_jobs, 0)

        joined_logs = "\n".join(log_buf.messages)
        self.assertIn("WARNING", joined_logs)
        self.assertIn("left-truncating prompt", joined_logs)

    def test_legacy_completion_non_overflow_error_does_not_retry_and_faults_immediately(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-500-key",
            worker_name="w-500",
            horde_model="m",
            max_length=64,
            max_context_length=128,
            threads=1,
            prompt_format="auto-chatml",
        )
        logger, _ = self._make_logger("secret-500-key")
        worker = hw.HordeWorker(cfg, logger=logger)

        backend_calls = 0
        submits: list[dict[str, Any]] = []

        def fake_http(url: str, *, payload=None, **_kwargs):
            nonlocal backend_calls
            if url.endswith("/v1/completions"):
                backend_calls += 1
                raise hw.RetryableHttpError(
                    "HTTP 500 from http://127.0.0.1:8080/v1/completions: internal server error",
                    status_code=500,
                )
            if url.endswith("/api/v2/generate/text/submit"):
                submits.append(payload)
                return 200, {"reward": 0}
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-500-noretry",
                    "payload": {"prompt": "Some long prompt " * 20, "max_length": 32},
                }
            )

        self.assertEqual(backend_calls, 1)
        self.assertEqual(worker.completed_jobs, 0)
        self.assertEqual(worker.faulted_jobs, 1)
        self.assertEqual(
            submits,
            [{"id": "job-500-noretry", "generation": "", "state": "faulted"}],
        )

    def test_http_json_request_403_worker_maintenance_vs_fatal_auth(self) -> None:
        cases: list[tuple[int, bytes, type[Exception], bool | None]] = [
            (
                403,
                json.dumps(
                    {
                        "rc": "WorkerMaintenance",
                        "message": "Your worker is in maintenance mode because it was dropping too many jobs.",
                    }
                ).encode("utf-8"),
                hw.WorkerMaintenanceError,
                True,
            ),
            (
                403,
                json.dumps(
                    {
                        "rc": "WorkerMaintenance",
                        "message": "Worker is currently in maintenance mode.",
                    }
                ).encode("utf-8"),
                hw.WorkerMaintenanceError,
                False,
            ),
            (
                403,
                b"Plain text: worker put in Maintenance Mode by owner",
                hw.WorkerMaintenanceError,
                False,
            ),
            (
                403,
                json.dumps({"rc": "InvalidAPIKey", "message": "Forbidden"}).encode("utf-8"),
                hw.FatalAuthError,
                None,
            ),
            (
                401,
                json.dumps({"rc": "InvalidAPIKey", "message": "Unauthorized"}).encode("utf-8"),
                hw.FatalAuthError,
                None,
            ),
        ]

        # Confirm WorkerMaintenanceError does NOT inherit from FatalAuthError
        self.assertFalse(issubclass(hw.WorkerMaintenanceError, hw.FatalAuthError))

        for status_code, body_bytes, expected_exc, expected_auto in cases:
            def _make_urlopen(code: int, raw: bytes):
                def _fake_urlopen(req, timeout=None):
                    raise urllib.error.HTTPError(
                        req.full_url,
                        code,
                        "Err",
                        hdrs={},
                        fp=io.BytesIO(raw),
                    )
                return _fake_urlopen

            with mock.patch.object(
                urllib.request, "urlopen", side_effect=_make_urlopen(status_code, body_bytes)
            ):
                with self.assertRaises(expected_exc) as ctx:
                    hw.http_json_request("https://aihorde.net/api/v2/generate/text/pop", method="POST")
                if expected_auto is not None:
                    self.assertIsInstance(ctx.exception, hw.WorkerMaintenanceError)
                    self.assertNotIsInstance(ctx.exception, hw.FatalAuthError)
                    self.assertIs(ctx.exception.auto_triggered, expected_auto)

    def test_run_survives_auto_maintenance_clears_with_rate_limit_and_resumes_jobs(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-maint-key",
            worker_name="my-target-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.01,
            prompt_format="raw",
        )
        logger, log_buf = self._make_logger("secret-maint-key")
        worker = hw.HordeWorker(cfg, logger=logger)

        pop_count = 0
        put_calls: list[tuple[str, dict[str, Any]]] = []
        find_user_calls = 0
        submits: list[dict[str, Any]] = []
        wait_delays: list[float] = []

        # Monotonic clock:
        # hit 1 clear at t=1000.0 (allowed -> PUT #1)
        # hit 2 clear at t=1100.0 (only 100s since last < 300s cooldown -> skipped!)
        # hit 3 clear at t=1400.0 (400s since t=1000 -> allowed -> PUT #2)
        clock_seq = iter([1000.0, 1100.0, 1400.0, 1405.0, 1406.0, 1407.0, 1408.0])

        def fake_http(url: str, *, method: str = "GET", payload=None, **_kwargs):
            nonlocal pop_count, find_user_calls
            if url.endswith("/api/v2/generate/text/pop"):
                pop_count += 1
                if pop_count <= 3:
                    raise hw.WorkerMaintenanceError(
                        "HTTP 403: WorkerMaintenance dropping too many jobs",
                        auto_triggered=True,
                    )
                if pop_count == 4:
                    return 200, {
                        "id": "job-after-maint",
                        "payload": {"prompt": "hello", "max_length": 16, "seed": 77},
                    }
                worker.request_stop()
                return 200, {"id": None}
            if url.endswith("/api/v2/find_user"):
                find_user_calls += 1
                return 200, {"worker_ids": ["wid-other", "wid-target"]}
            if url.endswith("/api/v2/workers/wid-other") and method == "GET":
                return 200, {"id": "wid-other", "name": "some-other-worker"}
            if url.endswith("/api/v2/workers/wid-target") and method == "GET":
                return 200, {"id": "wid-target", "name": "my-target-worker"}
            if url.endswith("/api/v2/workers/wid-target") and method == "PUT":
                put_calls.append((url, dict(payload or {})))
                return 200, {"maintenance": False}
            if url.endswith("/v1/completions"):
                return 200, {"choices": [{"text": "back online!"}]}
            if url.endswith("/api/v2/generate/text/submit"):
                submits.append(payload)
                return 200, {"reward": 1.0}
            raise AssertionError(f"Unexpected HTTP call: {method} {url}")

        orig_wait = worker._stop_event.wait

        def fake_wait(timeout: float | None = None) -> bool:
            if timeout is not None:
                wait_delays.append(timeout)
            return orig_wait(0.0)

        with (
            mock.patch.object(hw, "http_json_request", side_effect=fake_http),
            mock.patch.object(hw.time, "monotonic", side_effect=lambda: next(clock_seq, 2000.0)),
            mock.patch.object(worker._stop_event, "wait", side_effect=fake_wait),
        ):
            rc = worker.run(once=False)

        self.assertEqual(rc, 0)
        self.assertEqual(worker.completed_jobs, 1)
        self.assertEqual(worker.faulted_jobs, 0)
        self.assertEqual(len(submits), 1)
        self.assertEqual(submits[0]["id"], "job-after-maint")
        self.assertEqual(submits[0]["generation"], "back online!")

        # Exponential maintenance backoff: 60s, 120s, 240s
        self.assertEqual(wait_delays[:3], [60.0, 120.0, 240.0])

        # worker_id resolved once and cached; PUT called twice (hit 2 skipped by cooldown)
        self.assertEqual(find_user_calls, 1)
        self.assertEqual(worker._worker_id, "wid-target")
        self.assertEqual(len(put_calls), 2)
        self.assertEqual(put_calls[0][1], {"maintenance": False})
        self.assertEqual(put_calls[1][1], {"maintenance": False})

        joined_logs = "\n".join(log_buf.messages)
        self.assertNotIn("Fatal", joined_logs)
        self.assertIn("cooldown active", joined_logs)

    def test_run_does_not_auto_clear_manual_maintenance_and_respects_hourly_cap(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-manual-key",
            worker_name="manual-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=4096,
            threads=1,
            poll_interval=0.01,
        )
        logger, _ = self._make_logger("secret-manual-key")
        worker = hw.HordeWorker(cfg, logger=logger)

        pop_count = 0
        put_calls = 0

        def fake_http_manual(url: str, *, method: str = "GET", payload=None, **_kwargs):
            nonlocal pop_count, put_calls
            if url.endswith("/api/v2/generate/text/pop"):
                pop_count += 1
                if pop_count <= 2:
                    raise hw.WorkerMaintenanceError(
                        "HTTP 403: WorkerMaintenance manual pause",
                        auto_triggered=False,
                    )
                worker.request_stop()
                return 200, {"id": None}
            if method == "PUT":
                put_calls += 1
            raise AssertionError(f"Should not call {method} {url} during manual maintenance")

        with (
            mock.patch.object(hw, "http_json_request", side_effect=fake_http_manual),
            mock.patch.object(worker._stop_event, "wait", return_value=False),
        ):
            rc = worker.run(once=False)

        self.assertEqual(rc, 0)
        self.assertEqual(pop_count, 3)
        self.assertEqual(put_calls, 0)

        # Also verify once=True exits cleanly with code 0 on WorkerMaintenanceError
        worker_once = hw.HordeWorker(cfg, logger=logger)
        with mock.patch.object(
            hw,
            "http_json_request",
            side_effect=hw.WorkerMaintenanceError("HTTP 403: WorkerMaintenance", auto_triggered=True),
        ):
            self.assertEqual(worker_once.run(once=True), 0)

        # Verify hourly cap (AUTO_MAINTENANCE_MAX_PER_HOUR = 3)
        worker_cap = hw.HordeWorker(cfg, logger=logger)
        worker_cap._worker_id = "wid-cap"
        cap_puts = 0

        def fake_put(url: str, *, method: str = "GET", payload=None, **_kwargs):
            nonlocal cap_puts
            if method == "PUT":
                cap_puts += 1
                return 200, {"maintenance": False}
            raise AssertionError(f"Unexpected {method} {url}")

        # 4 attempts spaced 400s apart within 1 hour: first 3 succeed, 4th blocked; 5th after >3600s succeeds
        times = iter([1000.0, 1400.0, 1800.0, 2200.0, 4700.0])
        with (
            mock.patch.object(hw, "http_json_request", side_effect=fake_put),
            mock.patch.object(hw.time, "monotonic", side_effect=lambda: next(times)),
        ):
            self.assertTrue(worker_cap._try_clear_auto_maintenance())
            self.assertTrue(worker_cap._try_clear_auto_maintenance())
            self.assertTrue(worker_cap._try_clear_auto_maintenance())
            self.assertFalse(worker_cap._try_clear_auto_maintenance())
            self.assertTrue(worker_cap._try_clear_auto_maintenance())
        self.assertEqual(cap_puts, 4)

    def test_try_clear_auto_maintenance_failed_attempts_consume_cooldown_and_hourly_limit(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-fail-rl",
            worker_name="rl-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=4096,
            threads=1,
        )
        logger, _ = self._make_logger("secret-fail-rl")
        worker = hw.HordeWorker(cfg, logger=logger)

        http_calls = 0

        def always_fail(url: str, **_kwargs):
            nonlocal http_calls
            http_calls += 1
            raise hw.RetryableHttpError("HTTP 503: unavailable", status_code=503)

        # t=1000: fails (consumes slot 1)
        # t=1100: within 300s cooldown -> skipped (no HTTP call)
        # t=1400: fails (consumes slot 2)
        # t=1800: fails (consumes slot 3)
        # t=2200: hourly cap (3/h) reached -> skipped (no HTTP call)
        times = iter([1000.0, 1100.0, 1400.0, 1800.0, 2200.0])
        with (
            mock.patch.object(hw, "http_json_request", side_effect=always_fail),
            mock.patch.object(hw.time, "monotonic", side_effect=lambda: next(times)),
        ):
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertFalse(worker._try_clear_auto_maintenance())

        self.assertEqual(http_calls, 3)

    def test_try_clear_auto_maintenance_invalidates_worker_id_on_404_and_reresolves(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-404-key",
            worker_name="reborn-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=4096,
            threads=1,
        )
        logger, _ = self._make_logger("secret-404-key")
        worker = hw.HordeWorker(cfg, logger=logger)
        worker._worker_id = "stale-wid"

        calls: list[tuple[str, str]] = []

        def fake_http(url: str, *, method: str = "GET", payload=None, **_kwargs):
            calls.append((method, url))
            if method == "PUT" and url.endswith("/api/v2/workers/stale-wid"):
                # First call: transient 503 should NOT invalidate cached worker_id
                if len(calls) == 1:
                    raise hw.RetryableHttpError("HTTP 503 from /workers/stale-wid", status_code=503)
                # Second call: non-transient 404 MUST invalidate cached worker_id
                raise RuntimeError("HTTP 404 from /workers/stale-wid: Worker not found")
            if method == "GET" and url.endswith("/api/v2/find_user"):
                return 200, {"worker_ids": ["fresh-wid"]}
            if method == "GET" and url.endswith("/api/v2/workers/fresh-wid"):
                return 200, {"id": "fresh-wid", "name": "reborn-worker"}
            if method == "PUT" and url.endswith("/api/v2/workers/fresh-wid"):
                self.assertEqual(payload, {"maintenance": False})
                return 200, {"maintenance": False}
            raise AssertionError(f"Unexpected call: {method} {url}")

        times = iter([1000.0, 1400.0, 1800.0])
        with (
            mock.patch.object(hw, "http_json_request", side_effect=fake_http),
            mock.patch.object(hw.time, "monotonic", side_effect=lambda: next(times)),
        ):
            # 1. Transient 503 keeps _worker_id cached
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertEqual(worker._worker_id, "stale-wid")

            # 2. HTTP 404 invalidates _worker_id
            self.assertFalse(worker._try_clear_auto_maintenance())
            self.assertIsNone(worker._worker_id)

            # 3. Next attempt re-resolves via /find_user and succeeds on fresh-wid
            self.assertTrue(worker._try_clear_auto_maintenance())
            self.assertEqual(worker._worker_id, "fresh-wid")

        self.assertEqual(
            calls,
            [
                ("PUT", "https://aihorde.net/api/v2/workers/stale-wid"),
                ("PUT", "https://aihorde.net/api/v2/workers/stale-wid"),
                ("GET", "https://aihorde.net/api/v2/find_user"),
                ("GET", "https://aihorde.net/api/v2/workers/fresh-wid"),
                ("PUT", "https://aihorde.net/api/v2/workers/fresh-wid"),
            ],
        )

    def test_truncate_prompt_left_chatml_boundary_alignment(self) -> None:
        chatml_prompt = (
            "<|im_start|>system\nYou are a helpful roleplay partner.<|im_end|>\n"
            "<|im_start|>user\nFirst old message with lots of context.<|im_end|>\n"
            "<|im_start|>assistant\nFirst old reply from the assistant.<|im_end|>\n"
            "<|im_start|>user\nLatest question here?<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        # Cut mid-way through the first assistant reply -> should align cleanly to <|im_start|>user
        target = 85
        res = hw.truncate_prompt_left(chatml_prompt, target)
        self.assertTrue(res.startswith("<|im_start|>user\nLatest question here?"))
        self.assertLessEqual(len(res), target)
        self.assertFalse(res.startswith("<|im_end|>"))

        # Case with no <|im_start|> in tail, only a leading orphan <|im_end|>
        orphan_end_prompt = (
            "<|im_start|>user\n" + ("A" * 100) + "<|im_end|>\nTrailing continuation text that stays"
        )
        res_orphan = hw.truncate_prompt_left(orphan_end_prompt, 50)
        self.assertNotIn("<|im_end|>", res_orphan)
        self.assertTrue(res_orphan.startswith("Trailing continuation"))
        self.assertLessEqual(len(res_orphan), 50)

    def test_legacy_completion_exhausting_max_truncation_retries_submits_faulted(self) -> None:
        cfg = hw.WorkerConfig(
            backend_url="http://127.0.0.1:8080",
            horde_url="https://aihorde.net",
            api_key="secret-exhaust-key",
            worker_name="exhaust-worker",
            horde_model="Nanbeige/Nanbeige4.3-3B",
            max_length=64,
            max_context_length=64,
            threads=1,
            prompt_format="auto-chatml",
        )
        logger, _ = self._make_logger("secret-exhaust-key")
        worker = hw.HordeWorker(cfg, logger=logger)

        backend_calls = 0
        submits: list[dict[str, Any]] = []

        def fake_http(url: str, *, payload=None, **_kwargs):
            nonlocal backend_calls
            if url.endswith("/v1/completions"):
                backend_calls += 1
                raise RuntimeError(
                    "HTTP 400 from http://127.0.0.1:8080/v1/completions: prompt exceeds max_seq context"
                )
            if url.endswith("/api/v2/generate/text/submit"):
                submits.append(payload)
                return 200, {"reward": 0}
            raise AssertionError(f"Unexpected URL: {url}")

        with mock.patch.object(hw, "http_json_request", side_effect=fake_http):
            worker._slot_sem.acquire()
            worker._process_job(
                {
                    "id": "job-exhaust-1",
                    "payload": {"prompt": "word " * 300, "max_length": 32},
                }
            )

        self.assertEqual(backend_calls, hw.MAX_PROMPT_TRUNCATE_RETRIES + 1)
        self.assertEqual(worker.completed_jobs, 0)
        self.assertEqual(worker.faulted_jobs, 1)
        self.assertEqual(
            submits,
            [{"id": "job-exhaust-1", "generation": "", "state": "faulted"}],
        )

    def test_truncate_prompt_left_chatml_single_long_user_turn_preserves_body(self) -> None:
        long_chatml = (
            "<|im_start|>user\n"
            + ("hola mundo " * 3000)
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        res = hw.truncate_prompt_left(long_chatml, 2000)
        self.assertLessEqual(len(res), 2000)
        self.assertTrue(res.endswith("<|im_end|>\n<|im_start|>assistant\n"))
        user_body = res[: -len("<|im_end|>\n<|im_start|>assistant\n")]
        self.assertGreaterEqual(len(user_body), 1500)
        self.assertIn("hola mundo", user_body)

if __name__ == "__main__":
    unittest.main()
