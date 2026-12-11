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

if __name__ == "__main__":
    unittest.main()
