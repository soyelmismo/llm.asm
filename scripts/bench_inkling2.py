#!/usr/bin/env python3
"""Benchmark & hill-climb harness for Inkling-2-Mini IQ2_S on llama-server (RX 470 + CPU MoE)."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import fcntl
import glob
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SERVER = Path("/home/rot/llama.cpp/build/bin/llama-server")
DEFAULT_MODEL = REPO_ROOT / "models" / "inkling2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf"
DEFAULT_DSPARK = REPO_ROOT / "models" / "inkling2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf"
DEFAULT_LEDGER = REPO_ROOT / "docs" / "inkling2" / "ledger.jsonl"
GPU_LOCK_PATH = Path("/tmp/gemma4-gpu.lock")

RE_DPM_ACTIVE = re.compile(r"^\s*\d+:\s+(\d+)\s*Mhz\s*\*", re.IGNORECASE)
RE_PROC_KB = re.compile(r"^(VmRSS|VmHWM):\s+(\d+)\s+kB", re.MULTILINE)

PROMPT_TEMPLATES = [
    "Explain in one clear paragraph how Vulkan compute shaders execute subgroup reductions on GPU hardware. Request ID {uid}.",
    "Describe the key differences between sliding window attention and full causal attention in transformer models. Request ID {uid}.",
    "Summarize how sparse mixture-of-experts routing selects top-k experts per token during inference. Request ID {uid}.",
    "Explain why memory bandwidth limits autoregressive token decoding speed on discrete GPUs. Request ID {uid}.",
    "Outline the main advantages of quantized KV caches for supporting 32K token context windows. Request ID {uid}.",
    "Describe how speculative decoding verifies draft tokens in parallel without changing greedy output. Request ID {uid}.",
    "Explain the role of RMSNorm and residual connections in stabilizing deep transformer architectures. Request ID {uid}.",
    "Summarize how continuous batching improves aggregate throughput across concurrent inference streams. Request ID {uid}.",
]


class GpuLock:
    def __init__(self, lock_path: Path = GPU_LOCK_PATH) -> None:
        self.lock_path = lock_path
        self._fp: Any = None

    def __enter__(self) -> "GpuLock":
        self._fp = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[bench_inkling2] Waiting for GPU lock {self.lock_path}...", file=sys.stderr, flush=True)
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
        self._fp.seek(0)
        self._fp.truncate()
        self._fp.write(
            f"pid={os.getpid()} acquired_utc={datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
        )
        self._fp.flush()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._fp is not None:
            try:
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
            finally:
                self._fp.close()
                self._fp = None


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def discover_amd_gpu() -> dict[str, Any]:
    chosen: Path | None = None
    for cand_str in sorted(glob.glob("/sys/class/drm/card*/device")):
        cand = Path(cand_str)
        if not (cand / "mem_info_vram_used").is_file():
            continue
        if (_read_text(cand / "vendor") or "").lower() == "0x1002":
            chosen = cand
            break
        if chosen is None:
            chosen = cand
    if chosen is None:
        return {"device_dir": None, "hwmon_temp": None}
    hwmon_temp: Path | None = None
    for hm in sorted(glob.glob(str(chosen / "hwmon" / "hwmon*" / "temp1_input"))):
        hwmon_temp = Path(hm)
        break
    return {"device_dir": chosen, "hwmon_temp": hwmon_temp}


def sample_hw(gpu_info: dict[str, Any], server_pid: int | None) -> dict[str, Any]:
    dev: Path | None = gpu_info.get("device_dir")
    out: dict[str, Any] = {
        "vram_mib": None,
        "gtt_mib": None,
        "sclk_mhz": None,
        "mclk_mhz": None,
        "temp_c": None,
        "rss_mib": None,
        "hwm_mib": None,
    }
    if dev is not None:
        vr = _read_text(dev / "mem_info_vram_used")
        gt = _read_text(dev / "mem_info_gtt_used")
        if vr and vr.isdigit():
            out["vram_mib"] = round(int(vr) / 1048576.0, 2)
        if gt and gt.isdigit():
            out["gtt_mib"] = round(int(gt) / 1048576.0, 2)
        for key, fname in (("sclk_mhz", "pp_dpm_sclk"), ("mclk_mhz", "pp_dpm_mclk")):
            txt = _read_text(dev / fname)
            if txt:
                for ln in txt.splitlines():
                    m = RE_DPM_ACTIVE.match(ln)
                    if m:
                        out[key] = int(m.group(1))
                        break
        tp: Path | None = gpu_info.get("hwmon_temp")
        if tp:
            tr = _read_text(tp)
            if tr and tr.lstrip("-").isdigit():
                out["temp_c"] = round(int(tr) / 1000.0, 1)

    if server_pid is not None:
        st = _read_text(Path(f"/proc/{server_pid}/status"))
        if st:
            for k, val_s in RE_PROC_KB.findall(st):
                mib = round(int(val_s) / 1024.0, 2)
                if k == "VmRSS":
                    out["rss_mib"] = mib
                elif k == "VmHWM":
                    out["hwm_mib"] = mib
    return out


class ServerMonitor:
    def __init__(self, gpu_info: dict[str, Any], server_pid: int, interval_s: float = 0.1) -> None:
        self.gpu_info = gpu_info
        self.server_pid = server_pid
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_vram_mib = 0.0
        self.peak_gtt_mib = 0.0
        self.max_sclk_mhz = 0
        self.max_mclk_mhz = 0
        self.peak_temp_c = 0.0
        self.peak_rss_mib = 0.0
        self.peak_hwm_mib = 0.0
        self.samples = 0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            s = sample_hw(self.gpu_info, self.server_pid)
            self.samples += 1
            if s["vram_mib"] is not None and s["vram_mib"] > self.peak_vram_mib:
                self.peak_vram_mib = s["vram_mib"]
            if s["gtt_mib"] is not None and s["gtt_mib"] > self.peak_gtt_mib:
                self.peak_gtt_mib = s["gtt_mib"]
            if s["sclk_mhz"] is not None and s["sclk_mhz"] > self.max_sclk_mhz:
                self.max_sclk_mhz = s["sclk_mhz"]
            if s["mclk_mhz"] is not None and s["mclk_mhz"] > self.max_mclk_mhz:
                self.max_mclk_mhz = s["mclk_mhz"]
            if s["temp_c"] is not None and s["temp_c"] > self.peak_temp_c:
                self.peak_temp_c = s["temp_c"]
            if s["rss_mib"] is not None and s["rss_mib"] > self.peak_rss_mib:
                self.peak_rss_mib = s["rss_mib"]
            if s["hwm_mib"] is not None and s["hwm_mib"] > self.peak_hwm_mib:
                self.peak_hwm_mib = s["hwm_mib"]
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "peak_vram_mib": round(self.peak_vram_mib, 1),
            "peak_gtt_mib": round(self.peak_gtt_mib, 1),
            "max_sclk_mhz": self.max_sclk_mhz,
            "max_mclk_mhz": self.max_mclk_mhz,
            "peak_temp_c": round(self.peak_temp_c, 1),
            "peak_rss_mib": round(self.peak_rss_mib, 1),
            "peak_hwm_mib": round(self.peak_hwm_mib, 1),
        }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> tuple[bool, float, str]:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.monotonic()
    last_err = ""
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, round(time.monotonic() - t0, 2), f"server exited rc={proc.returncode}"
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                if resp.status == 200 and "ok" in body.lower():
                    return True, round(time.monotonic() - t0, 2), body.strip()
                last_err = f"http {resp.status}: {body[:120]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.25)
    return False, round(time.monotonic() - t0, 2), f"timeout: {last_err}"


def check_coherence(text: str) -> list[str]:
    issues: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return ["EMPTY_OUTPUT"]
    low = stripped.lower()
    for bad in ("<pad>", "<unused", "<unk>", "<|message_model|>", "<|content_thinking|>"):
        if bad in low:
            issues.append(f"FORBIDDEN_TOKEN({bad})")
    words = re.findall(r"\S+", stripped)
    consec = 1
    for i in range(1, len(words)):
        if words[i].lower() == words[i - 1].lower():
            consec += 1
            if consec >= 4:
                issues.append(f"WORD_LOOP({words[i]})")
                break
        else:
            consec = 1
    if len(words) >= 12:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            sh = tuple(w.lower() for w in words[i : i + 4])
            counts[sh] = counts.get(sh, 0) + 1
            if counts[sh] >= 3:
                issues.append("SHINGLE_LOOP")
                break
    return issues


def send_chat_request(port: int, prompt: str, max_tokens: int, timeout_s: float = 240.0) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload = {
        "model": "inkling2-mini",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "cache_prompt": False,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    wall_ms = (time.monotonic() - t0) * 1000.0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = (msg.get("content") or "").strip()
    reasoning_content = (msg.get("reasoning_content") or "").strip()
    coherence_issues: list[str] = []
    if not content:
        coherence_issues.append("REASONING_ONLY_OUTPUT" if reasoning_content else "EMPTY_OUTPUT")
    else:
        coherence_issues.extend(check_coherence(content))
    if reasoning_content:
        for iss in check_coherence(reasoning_content):
            coherence_issues.append(f"REASONING_{iss}")
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    return {
        "wall_ms": round(wall_ms, 2),
        "content": content,
        "reasoning_content": reasoning_content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_n": timings.get("prompt_n") or usage.get("prompt_tokens") or 0,
        "prompt_ms": timings.get("prompt_ms") or 0.0,
        "predicted_n": timings.get("predicted_n") or usage.get("completion_tokens") or 0,
        "predicted_ms": timings.get("predicted_ms") or 0.0,
        "prompt_per_second": timings.get("prompt_per_second") or 0.0,
        "predicted_per_second": timings.get("predicted_per_second") or 0.0,
        "draft_n": timings.get("draft_n"),
        "draft_n_accepted": timings.get("draft_n_accepted"),
        "coherence_issues": coherence_issues,
    }


def run_concurrent_rep(port: int, conc: int, max_tokens: int, rep_uid: str) -> dict[str, Any]:
    barrier = threading.Barrier(conc)

    def worker(slot: int) -> dict[str, Any]:
        uid = f"{rep_uid}-s{slot}-{time.time_ns() % 1000000}"
        prompt = PROMPT_TEMPLATES[(slot + hash(rep_uid)) % len(PROMPT_TEMPLATES)].format(uid=uid)
        barrier.wait()
        return send_chat_request(port, prompt, max_tokens)

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(worker, i) for i in range(conc)]
        streams = [f.result() for f in futs]
    wall_ms = (time.monotonic() - t0) * 1000.0

    total_prompt = sum(s["prompt_n"] for s in streams)
    total_pred = sum(s["predicted_n"] for s in streams)
    max_prompt_ms = max((s["prompt_ms"] for s in streams), default=0.0)
    max_pred_ms = max((s["predicted_ms"] for s in streams), default=0.0)

    agg_prefill = round(total_prompt / (max_prompt_ms / 1000.0), 2) if max_prompt_ms > 0 else 0.0
    # Use max(predicted_ms) for pure decode phase, and wall_ms for end-to-end throughput
    agg_decode = round(total_pred / (max_pred_ms / 1000.0), 2) if max_pred_ms > 0 else 0.0
    per_stream_decode = round(agg_decode / conc, 2) if conc > 0 else 0.0
    e2e_tok_s = round(total_pred / (wall_ms / 1000.0), 2) if wall_ms > 0 else 0.0
    issues = [iss for s in streams for iss in s["coherence_issues"]]

    total_draft_n = sum((s["draft_n"] or 0) for s in streams)
    total_draft_acc = sum((s["draft_n_accepted"] or 0) for s in streams)
    draft_acc_rate = round(total_draft_acc / total_draft_n, 4) if total_draft_n > 0 else None

    return {
        "conc": conc,
        "wall_ms": round(wall_ms, 1),
        "total_draft_n": total_draft_n,
        "total_draft_accepted": total_draft_acc,
        "draft_accept_rate": draft_acc_rate,
        "total_prompt_toks": total_prompt,
        "total_pred_toks": total_pred,
        "max_prompt_ms": round(max_prompt_ms, 1),
        "max_pred_ms": round(max_pred_ms, 1),
        "agg_prefill_tok_s": agg_prefill,
        "agg_decode_tok_s": agg_decode,
        "per_stream_tok_s": per_stream_decode,
        "e2e_tok_s": e2e_tok_s,
        "coherent": len(issues) == 0,
        "coherence_issues": issues,
        "sample_preview": (streams[0]["content"][:140].replace("\n", " ")) if streams else "",
    }


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark harness for Inkling-2-Mini IQ2_S on llama-server.")
    p.add_argument("--tag", required=True, help="Experiment tag written to ledger.jsonl.")
    p.add_argument("--server-bin", "--server", dest="server", type=Path, default=DEFAULT_SERVER)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    p.add_argument("--ctx", type=int, default=32768)
    p.add_argument("--concs", type=str, default="1,4", help="Comma-separated concurrencies (default: 1,4).")
    p.add_argument("--gen", type=int, default=64, help="max_tokens per request (default: 64).")
    p.add_argument("--reps", type=int, default=2, help="Repetitions per concurrency (default: 2).")
    p.add_argument("--cooldown", type=float, default=1.5, help="Cooldown seconds before/after server run.")
    p.add_argument("--gtt-limit-mib", type=float, default=512.0)
    p.add_argument("--port", type=int, default=0, help="Port (0 = auto free port).")
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--ot", type=str, default=None, help="Override tensor pattern (-ot).")
    p.add_argument("--ctk", type=str, default="q8_0")
    p.add_argument("--ctv", type=str, default="q8_0")
    p.add_argument("--np", type=int, default=None, help="Parallel slots (-np; default = max(concs)).")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--threads-batch", type=int, default=4)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--ubatch", type=int, default=256)
    p.add_argument("--no-op-offload", action="store_true")
    p.add_argument("--dspark", action="store_true", help="Enable DSpark Q8_0 draft model.")
    p.add_argument("--dspark-model", type=Path, default=DEFAULT_DSPARK)
    p.add_argument("--draft-n-max", type=int, default=8)
    p.add_argument("--poll", type=int, default=None)
    p.add_argument("--moe-cache-mib", type=int, default=0, help="GPU MoE cache size in MiB (--moe-cache-mib N).")
    p.add_argument("--moe-cache-cpu-share", type=float, default=None, help="CPU share for MoE cache misses (--moe-cache-cpu-share F).")
    p.add_argument("--cpu-moe", action="store_true", help="Keep all MoE weights in CPU (-cmoe).")
    p.add_argument("--n-cpu-moe", type=int, default=None, help="Keep first N layers MoE weights in CPU (-ncmoe N).")
    p.add_argument("--override-kv", action="append", default=[], help="Override model metadata KV (--override-kv STR, repeatable).")
    p.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env var (repeatable).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    concs = [int(x.strip()) for x in args.concs.split(",") if x.strip()]
    np_slots = args.np if args.np is not None else max(concs)
    port = args.port if args.port > 0 else find_free_port()

    cmd = [
        str(args.server),
        "-m", str(args.model),
        "--fit", "off",
        "-c", str(args.ctx),
        "-kvu",
        "--cont-batching",
        "-fa", "on",
        "--cache-ram", "1024",
        "--cache-reuse", "0",
        "--reasoning-format", "auto",
        "--reasoning-effort", "none",
        "--reasoning-budget", "-1",
        "--metrics",
        "--slots",
        "--no-webui",
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", str(args.ngl),
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-np", str(np_slots),
        "-t", str(args.threads),
        "-tb", str(args.threads_batch),
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
    ]
    if args.ot:
        cmd.extend(["-ot", args.ot])
    if args.no_op_offload:
        cmd.append("--no-op-offload")
    if args.poll is not None:
        cmd.extend(["--poll", str(args.poll)])
    if args.cpu_moe:
        cmd.append("-cmoe")
    if args.n_cpu_moe is not None:
        cmd.extend(["-ncmoe", str(args.n_cpu_moe)])
    if args.moe_cache_mib and args.moe_cache_mib > 0:
        cmd.extend(["--moe-cache-mib", str(args.moe_cache_mib)])
    if args.moe_cache_cpu_share is not None:
        cmd.extend(["--moe-cache-cpu-share", str(args.moe_cache_cpu_share)])
    for kv_ovr in args.override_kv:
        cmd.extend(["--override-kv", kv_ovr])
    if args.dspark:
        cmd.extend([
            "--spec-draft-model", str(args.dspark_model),
            "--spec-type", "draft-dspark",
            "--spec-draft-ngl", "99",
            "--spec-draft-n-max", str(args.draft_n_max),
            "--spec-draft-n-min", "0",
            "--spec-draft-p-min", "0",
            "--spec-draft-backend-sampling",
        ])

    env = os.environ.copy()
    for kv_str in args.env:
        if "=" in kv_str:
            k, v = kv_str.split("=", 1)
            env[k] = v

    gpu_info = discover_amd_gpu()
    server_log = Path(f"/tmp/llama_server_{args.tag}_{os.getpid()}.log")
    proc: subprocess.Popen[str] | None = None
    monitor: ServerMonitor | None = None

    with GpuLock(GPU_LOCK_PATH):
        if args.cooldown > 0:
            time.sleep(args.cooldown)
        before_hw = sample_hw(gpu_info, None)
        print(f"[bench_inkling2] START tag={args.tag} port={port} concs={concs} gen={args.gen} reps={args.reps}", flush=True)
        print(f"[bench_inkling2] CMD: {' '.join(cmd)}", flush=True)

        results: dict[str, Any] = {}
        startup_s = 0.0
        status = "FAIL"
        err_msg = ""

        try:
            with open(server_log, "w", encoding="utf-8") as log_fp:
                proc = subprocess.Popen(
                    cmd,
                    cwd=REPO_ROOT,
                    stdout=log_fp,
                    stderr=subprocess.STDOUT,
                    text=True,
                    env=env,
                    start_new_session=True,
                )
            monitor = ServerMonitor(gpu_info, proc.pid, interval_s=0.1)
            monitor.start()

            healthy, startup_s, health_msg = wait_for_health(port, proc, timeout_s=180.0)
            if not healthy:
                err_msg = f"health failed ({startup_s}s): {health_msg}"
                print(f"[bench_inkling2] ERROR: {err_msg}", file=sys.stderr, flush=True)
            else:
                print(f"[bench_inkling2] HEALTH OK in {startup_s:.2f}s (vram={monitor.peak_vram_mib:.1f} MiB, gtt={monitor.peak_gtt_mib:.1f} MiB, rss={monitor.peak_rss_mib:.1f} MiB)", flush=True)
                # Short warmup
                try:
                    _ = send_chat_request(port, "Say hi in three words.", max_tokens=8, timeout_s=120.0)
                except Exception as exc:
                    print(f"[bench_inkling2] Warmup warning: {exc}", file=sys.stderr, flush=True)

                for conc in concs:
                    bname = f"c{conc}"
                    reps_out: list[dict[str, Any]] = []
                    for rep in range(1, args.reps + 1):
                        r = run_concurrent_rep(port, conc, args.gen, f"{args.tag}-{bname}-r{rep}")
                        reps_out.append(r)
                        print(
                            f"  [{bname} rep {rep}/{args.reps}] prefill={r['agg_prefill_tok_s']} tok/s | "
                            f"decode={r['agg_decode_tok_s']} tok/s ({r['per_stream_tok_s']}/s) | "
                            f"wall={r['wall_ms']} ms | coherent={r['coherent']} | "
                            f"peak_vram={monitor.peak_vram_mib:.1f} MiB | peak_gtt={monitor.peak_gtt_mib:.1f} MiB",
                            flush=True,
                        )
                    results[bname] = {
                        "reps": len(reps_out),
                        "median_prefill_tok_s": round(statistics.median([x["agg_prefill_tok_s"] for x in reps_out]), 2),
                        "median_decode_tok_s": round(statistics.median([x["agg_decode_tok_s"] for x in reps_out]), 2),
                        "median_per_stream_tok_s": round(statistics.median([x["per_stream_tok_s"] for x in reps_out]), 2),
                        "median_e2e_tok_s": round(statistics.median([x["e2e_tok_s"] for x in reps_out]), 2),
                        "all_coherent": all(x["coherent"] for x in reps_out),
                        "samples": reps_out,
                    }
                status = "OK"
        except Exception as exc:
            err_msg = str(exc)
            print(f"[bench_inkling2] EXCEPTION: {err_msg}", file=sys.stderr, flush=True)
        finally:
            hw_summary = monitor.stop() if monitor is not None else {}
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=5.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
            if args.cooldown > 0:
                time.sleep(args.cooldown)

        after_hw = sample_hw(gpu_info, None)
        gtt_spill = (hw_summary.get("peak_gtt_mib") or 0.0) > args.gtt_limit_mib
        flags: list[str] = []
        if gtt_spill:
            flags.append(f"GTT_SPILL({hw_summary.get('peak_gtt_mib')}MiB>{args.gtt_limit_mib:.0f}MiB)")
        if status == "OK" and gtt_spill:
            status = "WARN_GTT_SPILL"
        if status in ("OK", "WARN_GTT_SPILL") and any(not v["all_coherent"] for v in results.values()):
            flags.append("INCOHERENT")
            status = "WARN_INCOHERENT"

        record = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tag": args.tag,
            "status": status,
            "error": err_msg or None,
            "flags": flags,
            "gtt_spill": gtt_spill,
            "git_commit": get_git_commit(),
            "startup_s": startup_s,
            "server_log": str(server_log),
            "config": {
                "ctx": args.ctx,
                "concs": concs,
                "gen": args.gen,
                "reps": args.reps,
                "ngl": args.ngl,
                "ot": args.ot,
                "ctk": args.ctk,
                "ctv": args.ctv,
                "np": np_slots,
                "threads": args.threads,
                "threads_batch": args.threads_batch,
                "batch": args.batch,
                "ubatch": args.ubatch,
                "no_op_offload": args.no_op_offload,
                "dspark": args.dspark,
                "draft_n_max": args.draft_n_max if args.dspark else None,
                "poll": args.poll,
                "server_bin": str(args.server),
                "cpu_moe": args.cpu_moe,
                "n_cpu_moe": args.n_cpu_moe,
                "moe_cache_mib": args.moe_cache_mib,
                "moe_cache_cpu_share": args.moe_cache_cpu_share,
                "override_kv": args.override_kv,
                "env": args.env,
            },
            "telemetry": {
                "before": before_hw,
                "during": hw_summary,
                "after": after_hw,
            },
            "results": results,
        }
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(args.ledger, "a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(
            f"[bench_inkling2] DONE tag={args.tag} status={status} startup={startup_s}s "
            f"peak_vram={hw_summary.get('peak_vram_mib')} MiB peak_gtt={hw_summary.get('peak_gtt_mib')} MiB "
            f"peak_rss={hw_summary.get('peak_rss_mib')} MiB flags={flags or ['OK']}",
            flush=True,
        )
        return 0 if status in ("OK", "WARN_GTT_SPILL") else 1


if __name__ == "__main__":
    raise SystemExit(main())
