#!/usr/bin/env python3
"""End-to-end live test suite for llm-asm HTTP/1.1 + SSE + C=8 + KV Prefix Cache server.
Uses Python 3 stdlib only.
"""
import argparse
import concurrent.futures
import http.client
import json
import socket
import sys
import time
import urllib.error
import urllib.request


def http_req(host, port, method, path, body=None, headers=None, timeout=120):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = body
    conn.request(method, path, body=data, headers=hdrs)
    resp = conn.getresponse()
    raw = resp.read()
    resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, resp_hdrs, raw


def raw_socket_req(host, port, payload_bytes, half_close=False, timeout=30):
    s = socket.create_connection((host, port), timeout=timeout)
    s.settimeout(timeout)
    s.sendall(payload_bytes)
    if half_close:
        s.shutdown(socket.SHUT_WR)
    chunks = []
    while True:
        try:
            d = s.recv(4096)
            if not d:
                break
            chunks.append(d)
        except socket.timeout:
            break
    s.close()
    return b"".join(chunks)


def parse_raw_http(raw):
    sep = raw.find(b"\r\n\r\n")
    assert sep != -1, f"Missing CRLFCRLF in raw response: {raw[:200]!r}"
    hdr_block = raw[:sep].decode("latin-1")
    body = raw[sep + 4:]
    status_line = hdr_block.split("\r\n", 1)[0]
    status = int(status_line.split()[1])
    return status, hdr_block, body


def test_health_models_cors(host, port):
    print("[1] GET /health, GET /v1/models, OPTIONS /v1/chat/completions ...")
    st, hdrs, raw = http_req(host, port, "GET", "/health")
    assert st == 200, f"/health status={st}"
    j = json.loads(raw)
    assert j.get("status") == "ok", f"/health body={j}"
    assert j.get("max_slots", 0) >= 1, f"max_slots invalid: {j}"
    assert j.get("max_seq", 0) >= 64, f"max_seq invalid: {j}"
    print(f"    /health OK: {j}")

    st, _, raw = http_req(host, port, "GET", "/v1/models")
    assert st == 200, f"/v1/models status={st}"
    mj = json.loads(raw)
    assert mj.get("object") == "list" and len(mj.get("data", [])) == 1, f"/v1/models={mj}"
    print(f"    /v1/models OK: id={mj['data'][0]['id']}")

    st, hdrs, _ = http_req(host, port, "OPTIONS", "/v1/chat/completions")
    assert st == 204, f"OPTIONS status={st}"
    assert hdrs.get("access-control-allow-origin") == "*", f"Missing CORS: {hdrs}"
    assert "POST" in hdrs.get("access-control-allow-methods", ""), f"Missing CORS methods: {hdrs}"
    print("    OPTIONS 204 + CORS OK")
    return j


def test_chat_non_stream(host, port):
    print("[2] POST /v1/chat/completions (non-streaming) ...")
    t0 = time.monotonic()
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
        "max_tokens": 32,
        "stream": False,
        "enable_thinking": False,
    })
    dt = time.monotonic() - t0
    assert st == 200, f"chat status={st} raw={raw[:300]!r}"
    j = json.loads(raw)
    msg = j["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = j["usage"]
    assert len(content.strip()) > 0, f"Empty content: {j}"
    assert usage["prompt_tokens"] > 0 and usage["completion_tokens"] > 0, f"Bad usage: {usage}"
    print(f"    OK ({dt:.2f}s, {usage['completion_tokens']} tok): {content.strip()[:120]!r}")


def test_chat_sse(host, port):
    print("[3] POST /v1/chat/completions (SSE streaming) ...")
    conn = http.client.HTTPConnection(host, port, timeout=120)
    payload = json.dumps({
        "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
        "max_tokens": 32,
        "stream": True,
        "enable_thinking": False,
    }).encode("utf-8")
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    ctype = resp.getheader("Content-Type", "")
    assert resp.status == 200, f"SSE status={resp.status}"
    assert "text/event-stream" in ctype, f"Bad Content-Type={ctype}"
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()

    frames = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    assert len(frames) >= 3, f"Too few SSE frames ({len(frames)}): {raw[:300]!r}"
    assert frames[-1].strip() == "[DONE]", f"Missing [DONE]: last={frames[-1]!r}"
    text_parts = []
    finish_reason = None
    for f in frames[:-1]:
        obj = json.loads(f)
        ch = obj["choices"][0]
        delta = ch.get("delta", {})
        if delta.get("content"):
            text_parts.append(delta["content"])
        if ch.get("finish_reason"):
            finish_reason = ch["finish_reason"]
    full = "".join(text_parts)
    assert len(full.strip()) > 0, f"Empty SSE text: frames={frames[:5]}"
    assert finish_reason in ("stop", "length"), f"Bad finish_reason={finish_reason}"
    print(f"    OK ({len(frames)-1} chunks, finish={finish_reason}): {full.strip()[:120]!r}")


def test_completions_non_stream(host, port):
    print("[4] POST /v1/completions (non-streaming) ...")
    st, _, raw = http_req(host, port, "POST", "/v1/completions", {
        "prompt": "The sun rises in the",
        "max_tokens": 16,
        "stream": False,
    })
    assert st == 200, f"/v1/completions status={st} raw={raw[:300]!r}"
    j = json.loads(raw)
    txt = j["choices"][0]["text"]
    assert len(txt) > 0, f"Empty completion text: {j}"
    print(f"    OK: {txt.strip()[:100]!r}")


def test_parallel_c8(host, port, max_slots):
    print(f"[5] Continuous Batching C=8 (max_slots={max_slots}) ...")
    # Baseline single stream
    t0 = time.monotonic()
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Explain in two sentences what gravity is."}],
        "max_tokens": 32,
        "stream": False,
        "enable_thinking": False,
    })
    dt1 = time.monotonic() - t0
    assert st == 200, f"baseline status={st}"
    j1 = json.loads(raw)
    toks1 = j1["usage"]["completion_tokens"]
    tps1 = toks1 / max(dt1, 1e-6)
    print(f"    Baseline 1-stream: {toks1} tok in {dt1:.2f}s = {tps1:.2f} tok/s")

    prompts = [
        "Name three colors of the rainbow.",
        "What is the largest planet in our solar system?",
        "Write a haiku about rain in the mountains.",
        "Explain what photosynthesis does in one sentence.",
        "Name two famous rivers in South America.",
        "What is the boiling point of water at sea level?",
        "Describe a cat in two short sentences.",
        "What are the primary ingredients of bread?",
    ]

    def run_one(idx, pr):
        t_s = time.monotonic()
        s_code, _, r_bytes = http_req(host, port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": pr}],
            "max_tokens": 32,
            "stream": False,
            "enable_thinking": False,
        }, timeout=180)
        return idx, s_code, r_bytes, time.monotonic() - t_s

    t_all0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(run_one, i, p) for i, p in enumerate(prompts)]
        results = [f.result() for f in futs]
    wall_all = time.monotonic() - t_all0

    contents = set()
    total_comp_toks = 0
    for idx, s_code, r_bytes, dt_i in sorted(results):
        assert s_code == 200, f"C=8 req {idx} failed: status={s_code} raw={r_bytes[:200]!r}"
        jj = json.loads(r_bytes)
        txt = (jj["choices"][0]["message"].get("content") or "").strip()
        ct = jj["usage"]["completion_tokens"]
        assert len(txt) > 0 and ct > 0, f"C=8 req {idx} empty: {jj}"
        contents.add(txt)
        total_comp_toks += ct
        print(f"      req[{idx}] ({dt_i:.2f}s, {ct} tok): {txt[:80]!r}")

    assert len(contents) == 8, f"Expected 8 distinct responses, got {len(contents)}"
    agg_tps = total_comp_toks / max(wall_all, 1e-6)
    print(f"    C=8 Aggregate: {total_comp_toks} tok in {wall_all:.2f}s = {agg_tps:.2f} tok/s (speedup {agg_tps/max(tps1,1e-6):.2f}x)")


def test_kv_prefix_cache_multisession(host, port):
    print("[6] Multi-Session KV Prefix Cache (LCP) ...")
    sys_a = "You are Alice's math tutor. Always answer concisely in English."
    sys_b = "You are Bob's history guide. Always answer concisely in English."

    # Session A Turn 1
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": sys_a},
            {"role": "user", "content": "What is 12 times 12?"},
        ],
        "max_tokens": 24,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200
    ja1 = json.loads(raw)
    ans_a1 = ja1["choices"][0]["message"]["content"]

    # Session B Turn 1
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": sys_b},
            {"role": "user", "content": "Who was the first president of the United States?"},
        ],
        "max_tokens": 24,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200
    jb1 = json.loads(raw)
    ans_b1 = jb1["choices"][0]["message"]["content"]

    # Session A Turn 2 (with history of A)
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": sys_a},
            {"role": "user", "content": "What is 12 times 12?"},
            {"role": "assistant", "content": ans_a1},
            {"role": "user", "content": "Now add 6 to that result."},
        ],
        "max_tokens": 24,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200
    ja2 = json.loads(raw)
    cached_a2 = ja2.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)

    # Session B Turn 2 (with history of B)
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "system", "content": sys_b},
            {"role": "user", "content": "Who was the first president of the United States?"},
            {"role": "assistant", "content": ans_b1},
            {"role": "user", "content": "In what year did he take office?"},
        ],
        "max_tokens": 24,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200
    jb2 = json.loads(raw)
    cached_b2 = jb2.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)

    print(f"    Session A Turn 2: prompt={ja2['usage']['prompt_tokens']} cached_tokens={cached_a2} ans={ja2['choices'][0]['message']['content'].strip()[:60]!r}")
    print(f"    Session B Turn 2: prompt={jb2['usage']['prompt_tokens']} cached_tokens={cached_b2} ans={jb2['choices'][0]['message']['content'].strip()[:60]!r}")
    assert cached_a2 > 0, f"Expected cached_tokens > 0 for Session A Turn 2: {ja2['usage']}"
    assert cached_b2 > 0, f"Expected cached_tokens > 0 for Session B Turn 2: {jb2['usage']}"
    print("    Multi-Session LCP Cache OK!")


def test_tool_calling(host, port):
    print("[7] Tool Calling + Multi-Turn Tool Replay + tool_choice='none' ...")
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Bogota or Paris"}
                },
                "required": ["city"],
            },
        },
    }]

    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "user", "content": "Please call the get_weather tool right now to check the weather in Paris."},
        ],
        "tools": tools,
        "max_tokens": 96,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200, f"tool call status={st} raw={raw[:300]!r}"
    j = json.loads(raw)
    ch = j["choices"][0]
    msg = ch["message"]
    fin = ch["finish_reason"]
    tcs = msg.get("tool_calls")
    print(f"    Turn 1: finish_reason={fin} tool_calls={tcs} content={msg.get('content')!r}")
    if tcs:
        assert fin == "tool_calls", f"Expected finish_reason='tool_calls', got {fin}"
        fn = tcs[0]["function"]
        assert fn["name"] == "get_weather", f"Unexpected tool name: {fn}"
        args = json.loads(fn["arguments"])
        assert isinstance(args, dict), f"Arguments not JSON object: {fn['arguments']}"
        tc_id = tcs[0]["id"]
    else:
        print("    [NOTE] Model did not emit tool_call tags on Turn 1; testing multi-turn replay with synthetic tool_calls.")
        tcs = [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }]
        tc_id = "call_1"

    # Turn 2: multi-turn tool replay
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": tcs},
            {"role": "tool", "tool_call_id": tc_id, "name": "get_weather", "content": '{"city":"Paris","temp_c":18,"condition":"sunny"}'},
        ],
        "tools": tools,
        "max_tokens": 48,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200, f"tool replay status={st} raw={raw[:300]!r}"
    j2 = json.loads(raw)
    c2 = (j2["choices"][0]["message"].get("content") or "").strip()
    assert len(c2) > 0, f"Empty tool replay answer: {j2}"
    print(f"    Turn 2 (tool replay) OK: {c2[:100]!r}")

    # tool_choice: "none"
    st, _, raw = http_req(host, port, "POST", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": "Say hello without calling any tools."}],
        "tools": tools,
        "tool_choice": "none",
        "max_tokens": 32,
        "stream": False,
        "enable_thinking": False,
    })
    assert st == 200, f"tool_choice=none status={st}"
    j3 = json.loads(raw)
    assert not j3["choices"][0]["message"].get("tool_calls"), f"Unexpected tool_calls with tool_choice=none: {j3}"
    print(f"    tool_choice='none' OK: {(j3['choices'][0]['message'].get('content') or '').strip()[:80]!r}")


def test_edge_cases(host, port):
    print("[8] HTTP Edge Cases (404, 400s, chunked, half-close, abrupt SSE disconnect) ...")
    # 404
    st, _, _ = http_req(host, port, "GET", "/v1/does_not_exist")
    assert st == 404, f"Expected 404, got {st}"

    # 400: broken JSON
    st, _, _ = http_req(host, port, "POST", "/v1/chat/completions", "{broken json", {"Content-Type": "application/json"})
    assert st == 400, f"Expected 400 for broken JSON, got {st}"

    # 400: empty messages
    st, _, _ = http_req(host, port, "POST", "/v1/chat/completions", {"messages": []})
    assert st == 400, f"Expected 400 for messages=[], got {st}"

    # 400: negative Content-Length
    raw = raw_socket_req(host, port, (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Content-Length: -5\r\n"
        b"\r\n"
    ))
    st, _, _ = parse_raw_http(raw)
    assert st == 400, f"Expected 400 for Content-Length: -5, got {st}"

    # Transfer-Encoding: chunked
    body_json = json.dumps({
        "messages": [{"role": "user", "content": "Say ok."}],
        "max_tokens": 8,
        "stream": False,
        "enable_thinking": False,
    }).encode("utf-8")
    p1 = body_json[:20]
    p2 = body_json[20:]
    chunked_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Content-Type: application/json\r\n"
        b"\r\n"
        + f"{len(p1):x}\r\n".encode() + p1 + b"\r\n"
        + f"{len(p2):x}\r\n".encode() + p2 + b"\r\n"
        + b"0\r\n\r\n"
    )
    raw = raw_socket_req(host, port, chunked_req, timeout=60)
    st, _, rbody = parse_raw_http(raw)
    assert st == 200, f"Chunked failed: status={st} body={rbody[:200]!r}"
    assert json.loads(rbody)["choices"][0]["message"]["content"] is not None

    # Half-close (shutdown SHUT_WR immediately after sending request)
    hc_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(body_json)}\r\n\r\n".encode()
        + body_json
    )
    raw = raw_socket_req(host, port, hc_req, half_close=True, timeout=60)
    st, _, rbody = parse_raw_http(raw)
    assert st == 200, f"Half-close failed: status={st} body={rbody[:200]!r}"
    assert json.loads(rbody)["choices"][0]["message"]["content"] is not None

    # Abrupt disconnect mid-SSE
    sse_body = json.dumps({
        "messages": [{"role": "user", "content": "Write a long story about the ocean."}],
        "max_tokens": 64,
        "stream": True,
        "enable_thinking": False,
    }).encode("utf-8")
    sse_req = (
        b"POST /v1/chat/completions HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Content-Type: application/json\r\n"
        + f"Content-Length: {len(sse_body)}\r\n\r\n".encode()
        + sse_body
    )
    s = socket.create_connection((host, port), timeout=30)
    s.sendall(sse_req)
    got = b""
    while got.count(b"data: ") < 2:
        d = s.recv(1024)
        if not d:
            break
        got += d
    s.close()  # abrupt disconnect mid-SSE!

    # Wait briefly for server to notice disconnect and release slot
    time.sleep(0.5)
    st, _, raw = http_req(host, port, "GET", "/health")
    assert st == 200, f"Post-disconnect /health status={st}"
    hj = json.loads(raw)
    assert hj.get("status") == "ok" and hj.get("active_sessions") == 0, f"Slot leaked after SSE disconnect: {hj}"
    print(f"    All edge cases OK! Post-disconnect /health={hj}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--smoke", action="store_true", help="Run only /health + 1 chat completion")
    args = ap.parse_args()

    hj = test_health_models_cors(args.host, args.port)
    test_chat_non_stream(args.host, args.port)
    if args.smoke:
        print("SMOKE TEST PASSED")
        return

    test_chat_sse(args.host, args.port)
    test_completions_non_stream(args.host, args.port)
    test_parallel_c8(args.host, args.port, hj.get("max_slots", 1))
    test_kv_prefix_cache_multisession(args.host, args.port)
    test_tool_calling(args.host, args.port)
    test_edge_cases(args.host, args.port)
    print("\nALL LIVE HTTP SERVER TESTS PASSED!")


if __name__ == "__main__":
    main()
