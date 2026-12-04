#!/usr/bin/env python3
"""Unit, adversarial, and HTTP contract tests for LFM3 formatter & server."""

from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from lfm3_format import (  # noqa: E402
    SEG_TEXT,
    SEG_TOKEN,
    TOK_BOS,
    TOK_IM_END,
    TOK_IM_START,
    TOK_THINK,
    TOK_THINK_END,
    TOK_TOOL_CALL_END,
    TOK_TOOL_CALL_START,
    TOK_TOOL_RESP_END,
    TOK_TOOL_RESP_START,
    TOK_TOOLS_END,
    TOK_TOOLS_START,
    build_prompt_segments,
    parse_lfm3_output,
)
from serve_lfm3_vk import TokenEvent, make_handler  # noqa: E402


SAMPLE_TOOLS = [
    {
        "type": "function",
        "cache_control": {"type": "ephemeral"},
        "function": {
            "name": "web_search",
            "description": "Search the web.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "recent": {"type": "boolean"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Run a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_secs": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
]


class TestLfm3Format(unittest.TestCase):
    def test_system_and_tools_injection_strips_cache_control(self):
        msgs = [
            {"role": "system", "content": "You are Thon."},
            {"role": "user", "content": "Search latest news"},
        ]
        segs = build_prompt_segments(msgs, tools=SAMPLE_TOOLS)
        toks = [v for t, v in segs if t == SEG_TOKEN]
        txt = b"".join(v for t, v in segs if t == SEG_TEXT).decode("utf-8")
        self.assertEqual(toks[0], TOK_BOS)
        self.assertIn(TOK_TOOLS_START, toks)
        self.assertIn(TOK_TOOLS_END, toks)
        self.assertIn("web_search", txt)
        self.assertNotIn("cache_control", txt)
        self.assertEqual(toks[-1], TOK_IM_START)
        self.assertTrue(txt.endswith("assistant\n"))

    def test_tool_choice_none_omits_tools(self):
        segs = build_prompt_segments(
            [{"role": "user", "content": "hi"}],
            tools=SAMPLE_TOOLS,
            tool_choice="none",
        )
        toks = [v for t, v in segs if t == SEG_TOKEN]
        self.assertNotIn(TOK_TOOLS_START, toks)

    def test_tool_choice_specific_function_filters(self):
        segs = build_prompt_segments(
            [{"role": "user", "content": "hi"}],
            tools=SAMPLE_TOOLS,
            tool_choice={"type": "function", "function": {"name": "web_search"}},
        )
        txt = b"".join(v for t, v in segs if t == SEG_TEXT).decode("utf-8")
        self.assertIn("web_search", txt)
        self.assertNotIn('"name":"terminal"', txt)

    def test_multi_turn_with_tool_call_and_tool_response(self):
        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Check news"},
            {
                "role": "assistant",
                "reasoning_content": "I should call web_search.",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": '{"query": "news", "limit": 5}',
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"results": []}'},
        ]
        segs = build_prompt_segments(msgs, tools=SAMPLE_TOOLS)
        toks = [v for t, v in segs if t == SEG_TOKEN]
        txt = b"".join(v for t, v in segs if t == SEG_TEXT).decode("utf-8")
        self.assertIn(TOK_THINK, toks)
        self.assertIn(TOK_THINK_END, toks)
        self.assertIn(TOK_TOOL_CALL_START, toks)
        self.assertIn(TOK_TOOL_CALL_END, toks)
        self.assertIn(TOK_TOOL_RESP_START, toks)
        self.assertIn(TOK_TOOL_RESP_END, toks)
        self.assertIn("<function=web_search>", txt)
        self.assertIn("<parameter=query>\nnews\n</parameter>", txt)
        self.assertIn("<parameter=limit>\n5\n</parameter>", txt)

    def test_long_utf8_prompt_chunking_respects_wire_limit(self):
        long_text = ("¡Hola España! ñáéíóú 🚀 " * 600)
        segs = build_prompt_segments([{"role": "user", "content": long_text}])
        for stype, val in segs:
            if stype == SEG_TEXT:
                self.assertLessEqual(len(val), 1024)
                val.decode("utf-8")  # must be valid UTF-8 boundary

    def test_parse_xml_tool_call_with_think_and_coercion(self):
        raw = (
            "<think>\nNeed to search news.\n</think>\n"
            "<tool_call>\n<function=web_search>\n"
            "<parameter=query>\nlatest AI news\n</parameter>\n"
            "<parameter=limit>\n5\n</parameter>\n"
            "<parameter=recent>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(parsed.reasoning_content, "Need to search news.")
        self.assertIsNone(parsed.content)
        self.assertEqual(len(parsed.tool_calls), 1)
        fn = parsed.tool_calls[0]["function"]
        self.assertEqual(fn["name"], "web_search")
        args = json.loads(fn["arguments"])
        self.assertEqual(args, {"query": "latest AI news", "limit": 5, "recent": True})

    def test_parse_multiple_tool_calls_and_multiline_param(self):
        raw = (
            "<think>Two tools.</think>"
            "<tool_call><function=terminal><parameter=command>\nls -la\npwd\n</parameter></function></tool_call>"
            "<tool_call><function=web_search><parameter=query>rust</parameter></function></tool_call>"
        )
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(len(parsed.tool_calls), 2)
        self.assertEqual(
            json.loads(parsed.tool_calls[0]["function"]["arguments"])["command"],
            "ls -la\npwd",
        )
        self.assertEqual(
            json.loads(parsed.tool_calls[1]["function"]["arguments"])["query"],
            "rust",
        )

    def test_parse_unclosed_think_graceful(self):
        raw = "<think>Still thinking when max_tokens hit"
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(parsed.reasoning_content, "Still thinking when max_tokens hit")
        self.assertIsNone(parsed.content)
        self.assertEqual(parsed.tool_calls, [])

    def test_parse_json_drift_fallback(self):
        raw = '<think>Calling search.</think>\n{"name": "web_search", "arguments": {"query": "weather"}}'
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0]["function"]["name"], "web_search")
        self.assertEqual(
            json.loads(parsed.tool_calls[0]["function"]["arguments"]),
            {"query": "weather"},
        )


class MockEngine:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.last_segments = None

    def generate(self, segments, max_tokens, temperature, top_p, seed, ckpt_hint_segs=0):
        self.last_segments = segments
        yield TokenEvent(kind="meta", prompt_tokens=42)
        for i, c in enumerate(self.chunks, 1):
            yield TokenEvent(kind="token", text=c, prompt_tokens=42, completion_tokens=i)
        yield TokenEvent(
            kind="done",
            prompt_tokens=42,
            completion_tokens=len(self.chunks),
            finish_reason="stop",
        )


class TestHttpContract(unittest.TestCase):
    def _run_server(self, chunks: list[str]):
        eng = MockEngine(chunks)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(eng, "lfm3-1.7b-looped"))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, port, eng

    def test_non_streaming_tool_call(self):
        srv, port, _ = self._run_server(
            [
                "<think>Searching.</think>",
                "<tool_call>\n<function=web_search>\n<parameter=query>\nnews\n</parameter>\n</function>\n</tool_call>",
            ]
        )
        try:
            body = json.dumps(
                {
                    "model": "lfm3-1.7b-looped",
                    "messages": [{"role": "user", "content": "news"}],
                    "tools": SAMPLE_TOOLS,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode())
            choice = data["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            self.assertEqual(choice["message"]["reasoning_content"], "Searching.")
            self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "web_search")
            self.assertEqual(data["usage"]["prompt_tokens"], 42)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_streaming_sse_tool_call(self):
        srv, port, _ = self._run_server(
            [
                "<th",
                "ink>Plan",
                "ning.</thi",
                "nk>\n<tool_",
                "call>\n<function=web_search>\n<parameter=query>\nBogota\n</parameter>\n</function>\n</tool_call>",
            ]
        )
        try:
            body = json.dumps(
                {
                    "model": "lfm3-1.7b-looped",
                    "stream": True,
                    "messages": [{"role": "user", "content": "news"}],
                    "tools": SAMPLE_TOOLS,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw_sse = resp.read().decode()
            events = [
                json.loads(line[6:])
                for line in raw_sse.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            reasoning = "".join(
                e["choices"][0]["delta"].get("reasoning_content", "") for e in events
            )
            tcs = [
                tc
                for e in events
                for tc in e["choices"][0]["delta"].get("tool_calls", [])
            ]
            finishes = [
                e["choices"][0]["finish_reason"]
                for e in events
                if e["choices"][0]["finish_reason"] is not None
            ]
            self.assertEqual(reasoning, "Planning.")
            self.assertEqual(len(tcs), 1)
            self.assertEqual(tcs[0]["function"]["name"], "web_search")
            self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"query": "Bogota"})
            self.assertEqual(finishes, ["tool_calls"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_streaming_sse_plain_text_with_tools_offered(self):
        srv, port, _ = self._run_server(
            ["<think>No tool needed.</think>\nHello there, friend!"]
        )
        try:
            body = json.dumps(
                {
                    "model": "lfm3-1.7b-looped",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": SAMPLE_TOOLS,
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw_sse = resp.read().decode()
            events = [
                json.loads(line[6:])
                for line in raw_sse.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            content = "".join(
                e["choices"][0]["delta"].get("content", "") for e in events
            )
            finishes = [
                e["choices"][0]["finish_reason"]
                for e in events
                if e["choices"][0]["finish_reason"] is not None
            ]
            self.assertEqual(content, "Hello there, friend!")
            self.assertEqual(finishes, ["stop"])
        finally:
            srv.shutdown()
            srv.server_close()




class TestAdversarialRegressions(unittest.TestCase):
    def test_truncated_tool_call_stays_in_content(self):
        raw = "<think>ok</think><tool_call><function=web_search><parameter=query>partial"
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(parsed.tool_calls, [])
        self.assertIn("<tool_call>", parsed.content or "")

    def test_tool_call_ignored_when_no_tools_offered(self):
        raw = "Example: <tool_call><function=foo><parameter=x>1</parameter></function></tool_call>"
        parsed = parse_lfm3_output(raw, tools=None)
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.content, raw)

    def test_null_tool_choice_function_no_crash(self):
        segs = build_prompt_segments(
            [{"role": "user", "content": "hi"}],
            tools=SAMPLE_TOOLS,
            tool_choice={"type": "function", "function": None},
        )
        txt = b"".join(v for t, v in segs if t == SEG_TEXT).decode("utf-8")
        self.assertNotIn("`None`", txt)


    def test_nan_inside_json_object_param_does_not_crash(self):
        raw = (
            "<tool_call><function=web_search>"
            "<parameter=query>{\"a\": NaN, \"b\": Infinity}</parameter>"
            "</function></tool_call>"
        )
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(len(parsed.tool_calls), 1)
        args = json.loads(parsed.tool_calls[0]["function"]["arguments"])
        self.assertIsInstance(args["query"], str)
        drift = '{"name": "web_search", "arguments": {"query": NaN}}'
        drift_inf = '{"name": "web_search", "arguments": {"x": 1e400}}'
        self.assertEqual(parse_lfm3_output(drift_inf, tools=SAMPLE_TOOLS).tool_calls, [])
        parsed2 = parse_lfm3_output(drift, tools=SAMPLE_TOOLS)
        self.assertEqual(parsed2.tool_calls, [])

    def test_inf_and_nan_coercion_safe(self):
        raw = (
            "<tool_call><function=web_search>"
            "<parameter=query>test</parameter>"
            "<parameter=limit>1e400</parameter>"
            "</function></tool_call>"
        )
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(len(parsed.tool_calls), 1)
        args = json.loads(parsed.tool_calls[0]["function"]["arguments"])
        self.assertEqual(args["limit"], "1e400")

    def test_legitimate_json_data_not_hijacked_by_drift_parser(self):
        raw = '{"name": "web_search", "arguments": {"query": "x"}, "status": "ok", "extra": 123}'
        parsed = parse_lfm3_output(raw, tools=SAMPLE_TOOLS)
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.content, raw)

    def test_empty_arguments_string_in_history_no_raw_param(self):
        msgs = [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": ""}}
                ],
            },
        ]
        segs = build_prompt_segments(msgs, tools=SAMPLE_TOOLS)
        txt = b"".join(v for t, v in segs if t == SEG_TEXT).decode("utf-8")
        self.assertNotIn("<parameter=raw>", txt)

    def test_streaming_split_stop_sequence_and_cached_tokens(self):
        class CachedMockEngine:
            def generate(self, segments, max_tokens, temperature, top_p, seed, ckpt_hint_segs=0):
                yield TokenEvent(kind="meta", prompt_tokens=100, cached_tokens=80)
                for i, c in enumerate(["Hello ", "wor", "ld ST", "OP_NOW extra"], 1):
                    yield TokenEvent(kind="token", text=c, prompt_tokens=100, cached_tokens=80, completion_tokens=i)
                yield TokenEvent(kind="done", prompt_tokens=100, cached_tokens=80, completion_tokens=4, finish_reason="stop")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(CachedMockEngine(), "lfm3-1.7b-looped"))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            body = json.dumps(
                {
                    "model": "lfm3-1.7b-looped",
                    "stream": True,
                    "stop": ["STOP_NOW"],
                    "temperature": 1e309 if False else "inf",
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                raw_sse = resp.read().decode()
            events = [
                json.loads(line[6:])
                for line in raw_sse.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            content = "".join(e["choices"][0]["delta"].get("content", "") for e in events)
            self.assertEqual(content, "Hello world ")
            self.assertEqual(events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], 80)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_chunked_transfer_encoding(self):
        class SimpleMockEngine:
            def generate(self, segments, max_tokens, temperature, top_p, seed, ckpt_hint_segs=0):
                yield TokenEvent(kind="meta", prompt_tokens=5, cached_tokens=0)
                yield TokenEvent(kind="token", text="OK", prompt_tokens=5, completion_tokens=1)
                yield TokenEvent(kind="done", prompt_tokens=5, completion_tokens=1, finish_reason="stop")

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(SimpleMockEngine(), "lfm3-1.7b-looped"))
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            import http.client
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            payload = json.dumps({"model": "lfm3-1.7b-looped", "messages": [{"role": "user", "content": "hi"}]}).encode()
            chunked = f"{len(payload):x}\r\n".encode() + payload + b"\r\n0\r\n\r\n"
            conn.request("POST", "/v1/chat/completions", body=chunked, headers={"Transfer-Encoding": "chunked", "Content-Type": "application/json"})
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode())
            self.assertEqual(data["choices"][0]["message"]["content"], "OK")
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()

if __name__ == "__main__":
    unittest.main(verbosity=2)
