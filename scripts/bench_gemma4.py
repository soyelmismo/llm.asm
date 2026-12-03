#!/usr/bin/env python3
"""Benchmark, deep-context soak, and greedy parity harness for build/asm-gemma4-vk.

Implements the inference-optimisation methodology for Gemma 4 E4B on AMD RX 470:
  - Serialized GPU lock via fcntl.flock on /tmp/gemma4-gpu.lock (1 GPU job at a time).
  - Real hardware telemetry sampling (VRAM, GTT, SCLK, MCLK, temp1) before, during,
    and after every run, with GTT_SPILL detection (gtt_used > 512 MiB or anomalous
    step_ms jump) and a 1.0s cooldown pause between runs to avoid amdgpu TTM
    fragmentation.
  - --tag <name> --reps <N>: measures medians of c1, c4, c8 at --ctx 32768
    --prompt-len 64 --gen 64 --bench, reports % of theoretical ceiling (THEORY.md),
    and appends one JSON line to 09-gemma4-vulkan/ledger.jsonl.
  - --deep: runs deep-context soak at --ctx 32768 (c4 @ plen=768, c8 @ plen=512 with
    SWA-512 wrap-around), verifying zero crashes and zero GTT spill.
  - --parity: verifies greedy output parity on 3 fixed prompts with zero crashes,
    zero degenerate loops, and zero <pad>/<unused> tokens.
"""

from __future__ import annotations

import argparse
import datetime
import fcntl
import glob
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "build" / "asm-gemma4-vk"
DEFAULT_MODEL = REPO_ROOT / "models" / "gemma4-e4b" / "gemma4-e4b-q4_0.g4bin"
DEFAULT_LEDGER = REPO_ROOT / "09-gemma4-vulkan" / "ledger.jsonl"
GPU_LOCK_PATH = Path("/tmp/gemma4-gpu.lock")

# Practical theoretical ceilings from 09-gemma4-vulkan/THEORY.md
# (RX 470 Polaris 10: 155 GB/s practical bandwidth, 2.13 TFLOPS @ 50% MFU)
CEILINGS = {
    "c1": {"decode_tok_s": 59.3, "prefill_tok_s": 268.0, "step_ms_floor": 16.9, "step_ms_anom": 120.0},
    "c4": {"decode_tok_s": 229.3, "prefill_tok_s": 268.0, "step_ms_floor": 17.4, "step_ms_anom": 160.0},
    "c8": {"decode_tok_s": 229.3, "prefill_tok_s": 268.0, "step_ms_floor": 34.9, "step_ms_anom": 250.0},
    "c4_deep": {"decode_tok_s": 195.0, "prefill_tok_s": 268.0, "step_ms_floor": 20.5, "step_ms_anom": 200.0},
    "c8_deep": {"decode_tok_s": 195.0, "prefill_tok_s": 268.0, "step_ms_floor": 41.0, "step_ms_anom": 300.0},
}

PARITY_PROMPTS = [
    "The capital of France is",
    "Quantum entanglement is a physical phenomenon where",
    "La capital de Colombia es",
]

RE_BANNER = re.compile(
    r"\[gemma4-vk\]\s+VRAM=(\d+)\s+MiB\s+\|\s+total_ctx=(\d+)\s+\|\s+conc=(\d+)\s+\|\s+cap_per_stream=(\d+)"
)
RE_PREFILL = re.compile(
    r"\[gemma4-vk\]\s+PREFILL:\s+(\d+)\s+toks\s+in\s+([0-9.]+)\s+ms\s+=\s+([0-9.]+)\s+tok/s"
)
RE_DECODE = re.compile(
    r"\[gemma4-vk\]\s+DECODE:\s+(\d+)\s+toks\s+in\s+([0-9.]+)\s+ms\s+=\s+([0-9.]+)\s+tok/s\s+agg\s+\(([0-9.]+)\s+tok/s/stream\)"
)
RE_DPM_ACTIVE = re.compile(r"^\s*\d+:\s+(\d+)\s*Mhz\s*\*", re.IGNORECASE)
RE_DPM_ALL = re.compile(r"^\s*\d+:\s+(\d+)\s*Mhz", re.IGNORECASE)


class GpuLock:
    """Exclusive process lock on /tmp/gemma4-gpu.lock using fcntl.flock."""

    def __init__(self, lock_path: Path = GPU_LOCK_PATH) -> None:
        self.lock_path = lock_path
        self._fp: Any = None

    def __enter__(self) -> "GpuLock":
        self._fp = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"[bench_gemma4] Waiting for GPU lock {self.lock_path}...",
                file=sys.stderr,
                flush=True,
            )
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
    """Locate the AMD GPU sysfs device directory (preferring vendor 0x1002)."""
    candidates = sorted(glob.glob("/sys/class/drm/card*/device"))
    chosen: Path | None = None
    for cand_str in candidates:
        cand = Path(cand_str)
        if not (cand / "mem_info_vram_used").is_file():
            continue
        vendor = (_read_text(cand / "vendor") or "").lower()
        if vendor == "0x1002":
            chosen = cand
            break
        if chosen is None:
            chosen = cand

    if chosen is None:
        return {"device_dir": None, "hwmon_temp": None, "vram_total_mib": None}

    hwmon_temp: Path | None = None
    for hm_str in sorted(glob.glob(str(chosen / "hwmon" / "hwmon*" / "temp1_input"))):
        hwmon_temp = Path(hm_str)
        break

    vram_total_raw = _read_text(chosen / "mem_info_vram_total")
    vram_total_mib = round(int(vram_total_raw) / (1024 * 1024), 2) if vram_total_raw and vram_total_raw.isdigit() else None

    return {
        "device_dir": chosen,
        "hwmon_temp": hwmon_temp,
        "vram_total_mib": vram_total_mib,
        "vendor": _read_text(chosen / "vendor"),
        "device": _read_text(chosen / "device"),
    }


def _parse_dpm_mhz(text: str | None) -> tuple[int | None, int | None]:
    """Return (active_mhz, max_mhz) from pp_dpm_sclk / pp_dpm_mclk."""
    if not text:
        return None, None
    active: int | None = None
    freqs: list[int] = []
    for line in text.splitlines():
        m_act = RE_DPM_ACTIVE.match(line)
        if m_act:
            active = int(m_act.group(1))
        m_all = RE_DPM_ALL.match(line)
        if m_all:
            freqs.append(int(m_all.group(1)))
    return active, (max(freqs) if freqs else None)


def sample_telemetry(gpu_info: dict[str, Any]) -> dict[str, Any]:
    """Read current VRAM, GTT, SCLK, MCLK, and temperature from sysfs."""
    dev: Path | None = gpu_info.get("device_dir")
    if dev is None:
        return {
            "vram_used_mib": None,
            "gtt_used_mib": None,
            "sclk_mhz": None,
            "mclk_mhz": None,
            "temp_c": None,
        }

    vram_raw = _read_text(dev / "mem_info_vram_used")
    gtt_raw = _read_text(dev / "mem_info_gtt_used")
    sclk_mhz, _ = _parse_dpm_mhz(_read_text(dev / "pp_dpm_sclk"))
    mclk_mhz, _ = _parse_dpm_mhz(_read_text(dev / "pp_dpm_mclk"))
    temp_path: Path | None = gpu_info.get("hwmon_temp")
    temp_raw = _read_text(temp_path) if temp_path else None

    return {
        "vram_used_mib": round(int(vram_raw) / (1024 * 1024), 2) if vram_raw and vram_raw.isdigit() else None,
        "gtt_used_mib": round(int(gtt_raw) / (1024 * 1024), 2) if gtt_raw and gtt_raw.isdigit() else None,
        "sclk_mhz": sclk_mhz,
        "mclk_mhz": mclk_mhz,
        "temp_c": round(int(temp_raw) / 1000.0, 1) if temp_raw and temp_raw.lstrip("-").isdigit() else None,
    }


class TelemetryMonitor:
    """Background sampler that polls GPU sysfs metrics while a run executes."""

    def __init__(self, gpu_info: dict[str, Any], interval_s: float = 0.1) -> None:
        self.gpu_info = gpu_info
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.samples.append(sample_telemetry(self.gpu_info))
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return self.summarize()

    def summarize(self) -> dict[str, Any]:
        def _max_field(key: str) -> float | int | None:
            vals = [s[key] for s in self.samples if s.get(key) is not None]
            return max(vals) if vals else None

        return {
            "sample_count": len(self.samples),
            "peak_vram_mib": _max_field("vram_used_mib"),
            "peak_gtt_mib": _max_field("gtt_used_mib"),
            "max_sclk_mhz": _max_field("sclk_mhz"),
            "max_mclk_mhz": _max_field("mclk_mhz"),
            "peak_temp_c": _max_field("temp_c"),
        }


def get_git_info() -> tuple[str, bool]:
    """Return (short_commit_hash, is_dirty)."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except Exception:
        dirty = False
    return commit, dirty


def parse_engine_output(stdout: str, stderr: str, expected_gen: int, expected_conc: int) -> dict[str, Any]:
    """Parse banner, prefill/decode metrics, errors, and generated text from asm-gemma4-vk."""
    combined = stdout + ("\n" + stderr if stderr else "")
    errors = [ln.strip() for ln in combined.splitlines() if "[gemma4-vk] ERROR:" in ln]

    banner_m = RE_BANNER.search(combined)
    prefill_m = RE_PREFILL.search(combined)
    decode_m = RE_DECODE.search(combined)

    vram_mib = int(banner_m.group(1)) if banner_m else None
    total_ctx = int(banner_m.group(2)) if banner_m else None
    conc = int(banner_m.group(3)) if banner_m else expected_conc
    cap_per_stream = int(banner_m.group(4)) if banner_m else None

    prefill_toks = int(prefill_m.group(1)) if prefill_m else None
    prefill_ms = float(prefill_m.group(2)) if prefill_m else None
    prefill_tok_s = float(prefill_m.group(3)) if prefill_m else None

    decode_toks = int(decode_m.group(1)) if decode_m else None
    decode_ms = float(decode_m.group(2)) if decode_m else None
    decode_tok_s = float(decode_m.group(3)) if decode_m else None
    decode_per_stream_tok_s = float(decode_m.group(4)) if decode_m else None

    step_ms: float | None = None
    if decode_per_stream_tok_s and decode_per_stream_tok_s > 0:
        step_ms = round(1000.0 / decode_per_stream_tok_s, 3)
    elif decode_ms is not None and expected_gen > 0:
        step_ms = round(decode_ms / expected_gen, 3)

    # Extract generated text: asm-gemma4-vk writes tokens to stdout and [gemma4-vk]
    # diagnostics/metrics to stderr (though we also handle mixed-stream fallback).
    stdout_clean_lines = [
        ln for ln in stdout.splitlines() if not ln.lstrip().startswith("[gemma4-vk]")
    ]
    generated_text = "\n".join(stdout_clean_lines).rstrip("\n")
    if not generated_text.strip() and banner_m and prefill_m and prefill_m.start() > banner_m.end():
        raw_slice = combined[banner_m.end() : prefill_m.start()]
        if raw_slice.startswith("\n"):
            raw_slice = raw_slice[1:]
        generated_text = raw_slice.rstrip("\n")

    return {
        "vram_mib": vram_mib,
        "total_ctx": total_ctx,
        "conc": conc,
        "cap_per_stream": cap_per_stream,
        "prefill_toks": prefill_toks,
        "prefill_ms": prefill_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_toks": decode_toks,
        "decode_ms": decode_ms,
        "decode_tok_s": decode_tok_s,
        "decode_per_stream_tok_s": decode_per_stream_tok_s,
        "step_ms": step_ms,
        "generated_text": generated_text,
        "errors": errors,
    }


def run_single(
    *,
    binary: Path,
    model: Path,
    ctx: int,
    conc: int,
    gen: int,
    gpu_info: dict[str, Any],
    gtt_limit_mib: float,
    step_ms_anom: float | None = None,
    bench: bool = True,
    prompt_len: int | None = None,
    prompt: str | None = None,
    timeout_s: int = 300,
) -> dict[str, Any]:
    """Execute one asm-gemma4-vk run with before/during/after telemetry and GTT_SPILL checks."""
    cmd = [
        str(binary),
        "-m",
        str(model),
        "--ctx",
        str(ctx),
        "--conc",
        str(conc),
        "--gen",
        str(gen),
    ]
    if bench:
        if prompt_len is not None:
            cmd.extend(["--prompt-len", str(prompt_len)])
        cmd.append("--bench")
    elif prompt is not None:
        cmd.extend(["-p", prompt])

    before = sample_telemetry(gpu_info)
    monitor = TelemetryMonitor(gpu_info, interval_s=0.1)
    monitor.start()
    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        rc = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        rc = -1
        stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    wall_s = round(time.monotonic() - t0, 3)
    during = monitor.stop()
    after = sample_telemetry(gpu_info)

    parsed = parse_engine_output(stdout, stderr, expected_gen=gen, expected_conc=conc)

    # Compute peak GTT across before, during, after
    gtt_candidates = [
        x
        for x in (before.get("gtt_used_mib"), during.get("peak_gtt_mib"), after.get("gtt_used_mib"))
        if x is not None
    ]
    peak_gtt_mib = max(gtt_candidates) if gtt_candidates else None

    vram_candidates = [
        x
        for x in (before.get("vram_used_mib"), during.get("peak_vram_mib"), after.get("vram_used_mib"))
        if x is not None
    ]
    peak_vram_mib = max(vram_candidates) if vram_candidates else None

    flags: list[str] = []
    gtt_spill = False
    if peak_gtt_mib is not None and peak_gtt_mib > gtt_limit_mib:
        gtt_spill = True
        flags.append(f"GTT_SPILL(gtt={peak_gtt_mib:.1f}MiB>{gtt_limit_mib:.0f}MiB)")
    if step_ms_anom is not None and parsed["step_ms"] is not None and parsed["step_ms"] > step_ms_anom:
        gtt_spill = True
        flags.append(f"GTT_SPILL(step_ms={parsed['step_ms']:.1f}>{step_ms_anom:.0f})")
    if timed_out:
        flags.append("TIMEOUT")
    if rc != 0:
        flags.append(f"EXIT_{rc}")
    if parsed["errors"]:
        flags.append("ENGINE_ERROR")
    if parsed["decode_tok_s"] is None or parsed["prefill_tok_s"] is None:
        flags.append("PARSE_ERROR")

    return {
        "cmd": cmd,
        "returncode": rc,
        "wall_s": wall_s,
        "ok": (rc == 0 and not timed_out and not parsed["errors"] and parsed["decode_tok_s"] is not None),
        "gtt_spill": gtt_spill,
        "flags": flags,
        "metrics": parsed,
        "telemetry": {
            "before": before,
            "during": during,
            "after": after,
            "peak_vram_mib": peak_vram_mib,
            "peak_gtt_mib": peak_gtt_mib,
        },
    }


def detect_step_outliers(runs: list[dict[str, Any]]) -> None:
    """Flag any run whose step_ms jumps anomalously (> 1.5x median) as GTT_SPILL."""
    steps = [r["metrics"]["step_ms"] for r in runs if r["ok"] and r["metrics"]["step_ms"] is not None]
    if len(steps) < 2:
        return
    med = statistics.median(steps)
    threshold = med * 1.5
    for r in runs:
        st = r["metrics"]["step_ms"]
        if st is not None and st > threshold:
            r["gtt_spill"] = True
            tag = f"GTT_SPILL(step_jump={st:.1f}ms>1.5x_med={med:.1f}ms)"
            if tag not in r["flags"]:
                r["flags"].append(tag)


def summarize_bucket(bucket_name: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute medians, ceiling percentages, telemetry maxima, and flags for a concurrency bucket."""
    detect_step_outliers(runs)
    ceiling = CEILINGS[bucket_name]

    ok_runs = [r for r in runs if r["ok"]]
    clean_runs = [r for r in ok_runs if not r["gtt_spill"]]

    def _med(source: list[dict[str, Any]], key: str) -> float | None:
        vals = [r["metrics"][key] for r in source if r["metrics"].get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None

    # Use all successful runs for strict honesty; also record clean_median if any GTT spill happened
    prefill_med = _med(ok_runs, "prefill_tok_s")
    decode_med = _med(ok_runs, "decode_tok_s")
    decode_stream_med = _med(ok_runs, "decode_per_stream_tok_s")
    step_ms_med = _med(ok_runs, "step_ms")
    vram_med = _med(ok_runs, "vram_mib")

    pct_decode = round(100.0 * decode_med / ceiling["decode_tok_s"], 2) if decode_med is not None else None
    pct_prefill = round(100.0 * prefill_med / ceiling["prefill_tok_s"], 2) if prefill_med is not None else None

    peak_vrams = [r["telemetry"]["peak_vram_mib"] for r in runs if r["telemetry"]["peak_vram_mib"] is not None]
    peak_gtts = [r["telemetry"]["peak_gtt_mib"] for r in runs if r["telemetry"]["peak_gtt_mib"] is not None]
    max_sclks = [r["telemetry"]["during"]["max_sclk_mhz"] for r in runs if r["telemetry"]["during"]["max_sclk_mhz"] is not None]
    max_mclks = [r["telemetry"]["during"]["max_mclk_mhz"] for r in runs if r["telemetry"]["during"]["max_mclk_mhz"] is not None]
    peak_temps = [r["telemetry"]["during"]["peak_temp_c"] for r in runs if r["telemetry"]["during"]["peak_temp_c"] is not None]

    gtt_spill_count = sum(1 for r in runs if r["gtt_spill"])
    all_flags = sorted({f for r in runs for f in r["flags"]})

    summary: dict[str, Any] = {
        "reps_total": len(runs),
        "reps_ok": len(ok_runs),
        "reps_clean": len(clean_runs),
        "gtt_spill_count": gtt_spill_count,
        "gtt_spill": gtt_spill_count > 0,
        "flags": all_flags,
        "median_prefill_tok_s": prefill_med,
        "median_decode_tok_s": decode_med,
        "median_decode_per_stream_tok_s": decode_stream_med,
        "median_step_ms": step_ms_med,
        "engine_vram_mib": int(vram_med) if vram_med is not None else None,
        "ceiling_decode_tok_s": ceiling["decode_tok_s"],
        "ceiling_prefill_tok_s": ceiling["prefill_tok_s"],
        "pct_decode_ceiling": pct_decode,
        "pct_prefill_ceiling": pct_prefill,
        "telemetry": {
            "peak_vram_mib": max(peak_vrams) if peak_vrams else None,
            "peak_gtt_mib": max(peak_gtts) if peak_gtts else None,
            "max_sclk_mhz": max(max_sclks) if max_sclks else None,
            "max_mclk_mhz": max(max_mclks) if max_mclks else None,
            "peak_temp_c": max(peak_temps) if peak_temps else None,
        },
        "samples": [
            {
                "rep": idx + 1,
                "ok": r["ok"],
                "gtt_spill": r["gtt_spill"],
                "flags": r["flags"],
                "prefill_tok_s": r["metrics"]["prefill_tok_s"],
                "decode_tok_s": r["metrics"]["decode_tok_s"],
                "step_ms": r["metrics"]["step_ms"],
                "peak_vram_mib": r["telemetry"]["peak_vram_mib"],
                "peak_gtt_mib": r["telemetry"]["peak_gtt_mib"],
                "max_sclk_mhz": r["telemetry"]["during"]["max_sclk_mhz"],
                "max_mclk_mhz": r["telemetry"]["during"]["max_mclk_mhz"],
                "peak_temp_c": r["telemetry"]["during"]["peak_temp_c"],
            }
            for idx, r in enumerate(runs)
        ],
    }
    if gtt_spill_count > 0 and clean_runs:
        summary["clean_median_decode_tok_s"] = _med(clean_runs, "decode_tok_s")
        summary["clean_median_prefill_tok_s"] = _med(clean_runs, "prefill_tok_s")
    return summary


def check_output_sanity(text: str) -> list[str]:
    """Check greedy output for <pad>/<unused> tokens or degenerate repetition loops."""
    issues: list[str] = []
    stripped = text.strip()
    if not stripped:
        issues.append("EMPTY_OUTPUT")
        return issues

    lower = stripped.lower()
    for bad in ("<pad>", "<unused", "<unk>"):
        if bad in lower:
            issues.append(f"FORBIDDEN_TOKEN({bad})")

    # 1. Consecutive identical word repetition (>= 4 in a row)
    words = re.findall(r"\S+", stripped)
    consec = 1
    for i in range(1, len(words)):
        if words[i].lower() == words[i - 1].lower():
            consec += 1
            if consec >= 4:
                issues.append(f"CONSECUTIVE_WORD_LOOP({words[i]})")
                break
        else:
            consec = 1

    # 2. Repeated 4-word shingle (>= 3 occurrences)
    if len(words) >= 12:
        shingle_counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            sh = tuple(w.lower() for w in words[i : i + 4])
            shingle_counts[sh] = shingle_counts.get(sh, 0) + 1
            if shingle_counts[sh] >= 3:
                issues.append(f"SHINGLE_LOOP({' '.join(sh)})")
                break

    # 3. Repeated non-empty line (>= 3 occurrences)
    lines = [ln.strip().lower() for ln in stripped.splitlines() if len(ln.strip()) >= 8]
    line_counts: dict[str, int] = {}
    for ln in lines:
        line_counts[ln] = line_counts.get(ln, 0) + 1
        if line_counts[ln] >= 3:
            issues.append("LINE_LOOP")
            break

    # 4. Character-level tail loop (same 10+ char block repeated >= 3 times consecutively)
    if re.search(r"(.{10,}?)\1\1", stripped):
        issues.append("CHAR_BLOCK_LOOP")

    return issues


def append_ledger(ledger_path: Path, record: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_summary_table(title: str, results: dict[str, dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Bucket':<8} {'Prefill':>9} {'%Ceil':>6} {'Decode':>9} {'%Ceil':>6} "
        f"{'Step(ms)':>9} {'VRAM':>6} {'PeakGTT':>8} {'SCLK/MCLK':>10} {'Temp':>6}  Flags"
    )
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        pf = f"{s['median_prefill_tok_s']:.2f}" if s["median_prefill_tok_s"] is not None else "ERR"
        pf_p = f"{s['pct_prefill_ceiling']:.1f}%" if s["pct_prefill_ceiling"] is not None else "-"
        dc = f"{s['median_decode_tok_s']:.2f}" if s["median_decode_tok_s"] is not None else "ERR"
        dc_p = f"{s['pct_decode_ceiling']:.1f}%" if s["pct_decode_ceiling"] is not None else "-"
        st = f"{s['median_step_ms']:.2f}" if s["median_step_ms"] is not None else "-"
        vr = f"{s['engine_vram_mib']}" if s["engine_vram_mib"] is not None else "-"
        t = s["telemetry"]
        gtt = f"{t['peak_gtt_mib']:.0f}M" if t["peak_gtt_mib"] is not None else "-"
        clks = f"{t['max_sclk_mhz'] or '-'}/{t['max_mclk_mhz'] or '-'}"
        tmp = f"{t['peak_temp_c']:.0f}C" if t["peak_temp_c"] is not None else "-"
        fl = ",".join(s["flags"]) if s["flags"] else "OK"
        print(f"{name:<8} {pf:>9} {pf_p:>6} {dc:>9} {dc_p:>6} {st:>9} {vr:>6} {gtt:>8} {clks:>10} {tmp:>6}  {fl}")


def run_bench_mode(args: argparse.Namespace, gpu_info: dict[str, Any]) -> int:
    commit, dirty = get_git_info()
    results: dict[str, dict[str, Any]] = {}
    concs = [1, 4, 8]
    first_run = True

    print(
        f"[bench_gemma4] BENCH tag={args.tag} commit={commit}{'*' if dirty else ''} "
        f"ctx={args.ctx} plen={args.prompt_len} gen={args.gen} reps={args.reps} cooldown={args.cooldown}s",
        flush=True,
    )

    for conc in concs:
        bucket = f"c{conc}"
        runs: list[dict[str, Any]] = []
        for rep in range(1, args.reps + 1):
            if not first_run and args.cooldown > 0:
                time.sleep(args.cooldown)
            first_run = False
            r = run_single(
                binary=args.binary,
                model=args.model,
                ctx=args.ctx,
                conc=conc,
                gen=args.gen,
                prompt_len=args.prompt_len,
                gpu_info=gpu_info,
                gtt_limit_mib=args.gtt_limit_mib,
                step_ms_anom=CEILINGS[bucket]["step_ms_anom"],
                bench=True,
            )
            runs.append(r)
            m = r["metrics"]
            t = r["telemetry"]
            print(
                f"  [{bucket} rep {rep}/{args.reps}] "
                f"prefill={m['prefill_tok_s']} tok/s | decode={m['decode_tok_s']} tok/s "
                f"(step={m['step_ms']} ms) | vram={m['vram_mib']} MiB | "
                f"peak_gtt={t['peak_gtt_mib']} MiB | sclk={t['during']['max_sclk_mhz']} "
                f"mclk={t['during']['max_mclk_mhz']} temp={t['during']['peak_temp_c']}C | "
                f"flags={r['flags'] or ['OK']}",
                flush=True,
            )
        results[bucket] = summarize_bucket(bucket, runs)

    print_summary_table(f"BENCH SUMMARY ({args.tag})", results)

    any_fail = any(s["reps_ok"] < s["reps_total"] for s in results.values())
    any_spill = any(s["gtt_spill"] for s in results.values())
    status = "FAIL" if any_fail else ("WARN_GTT_SPILL" if any_spill else "OK")

    record = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tag": args.tag,
        "mode": "bench",
        "status": status,
        "git_commit": commit,
        "git_dirty": dirty,
        "binary": str(args.binary.relative_to(REPO_ROOT)) if args.binary.is_relative_to(REPO_ROOT) else str(args.binary),
        "model": str(args.model.relative_to(REPO_ROOT)) if args.model.is_relative_to(REPO_ROOT) else str(args.model),
        "params": {
            "ctx": args.ctx,
            "prompt_len": args.prompt_len,
            "gen": args.gen,
            "reps": args.reps,
            "cooldown_s": args.cooldown,
            "gtt_limit_mib": args.gtt_limit_mib,
        },
        "gpu": {
            "device_dir": str(gpu_info["device_dir"]) if gpu_info["device_dir"] else None,
            "vendor": gpu_info.get("vendor"),
            "device": gpu_info.get("device"),
            "vram_total_mib": gpu_info.get("vram_total_mib"),
        },
        "results": results,
    }
    append_ledger(args.ledger, record)
    print(f"\n[bench_gemma4] Appended ledger entry to {args.ledger} (status={status})", flush=True)
    return 1 if any_fail else 0


def run_deep_mode(args: argparse.Namespace, gpu_info: dict[str, Any]) -> int:
    commit, dirty = get_git_info()
    specs = [
        ("c4_deep", 4, 768),
        ("c8_deep", 8, 512),
    ]
    deep_reps = args.reps if args.reps_explicit else 1
    results: dict[str, dict[str, Any]] = {}
    first_run = True

    print(
        f"[bench_gemma4] DEEP SOAK commit={commit}{'*' if dirty else ''} "
        f"ctx={args.ctx} gen={args.gen} reps={deep_reps} cooldown={args.cooldown}s",
        flush=True,
    )

    for bucket, conc, plen in specs:
        runs: list[dict[str, Any]] = []
        for rep in range(1, deep_reps + 1):
            if not first_run and args.cooldown > 0:
                time.sleep(args.cooldown)
            first_run = False
            r = run_single(
                binary=args.binary,
                model=args.model,
                ctx=args.ctx,
                conc=conc,
                gen=args.gen,
                prompt_len=plen,
                gpu_info=gpu_info,
                gtt_limit_mib=args.gtt_limit_mib,
                step_ms_anom=CEILINGS[bucket]["step_ms_anom"],
                bench=True,
                timeout_s=600,
            )
            runs.append(r)
            m = r["metrics"]
            t = r["telemetry"]
            print(
                f"  [{bucket} plen={plen} rep {rep}/{deep_reps}] "
                f"prefill={m['prefill_tok_s']} tok/s | decode={m['decode_tok_s']} tok/s "
                f"(step={m['step_ms']} ms) | vram={m['vram_mib']} MiB | "
                f"peak_gtt={t['peak_gtt_mib']} MiB | flags={r['flags'] or ['OK']}",
                flush=True,
            )
        results[bucket] = summarize_bucket(bucket, runs)

    print_summary_table("DEEP CONTEXT SOAK SUMMARY", results)

    any_crash = any(s["reps_ok"] < s["reps_total"] for s in results.values())
    any_spill = any(s["gtt_spill"] for s in results.values())
    passed = (not any_crash) and (not any_spill)
    status = "PASS" if passed else "FAIL"
    print(f"\n[bench_gemma4] DEEP GATE: {status} (crashes={any_crash}, gtt_spill={any_spill})", flush=True)

    if args.tag:
        record = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tag": args.tag,
            "mode": "deep",
            "status": status,
            "git_commit": commit,
            "git_dirty": dirty,
            "params": {"ctx": args.ctx, "gen": args.gen, "reps": deep_reps, "gtt_limit_mib": args.gtt_limit_mib},
            "results": results,
        }
        append_ledger(args.ledger, record)
        print(f"[bench_gemma4] Appended deep soak entry to {args.ledger}", flush=True)

    return 0 if passed else 1


def run_parity_mode(args: argparse.Namespace, gpu_info: dict[str, Any]) -> int:
    commit, dirty = get_git_info()
    parity_gen = args.gen if args.gen_explicit else 32
    ref_data: dict[str, str] = {}
    if args.parity_ref and args.parity_ref.is_file():
        ref_data = json.loads(args.parity_ref.read_text(encoding="utf-8"))

    print(
        f"[bench_gemma4] PARITY GATE commit={commit}{'*' if dirty else ''} "
        f"ctx={args.ctx} gen={parity_gen} prompts={len(PARITY_PROMPTS)}",
        flush=True,
    )

    all_passed = True
    outputs_map: dict[str, str] = {}
    for idx, prompt in enumerate(PARITY_PROMPTS):
        if idx > 0 and args.cooldown > 0:
            time.sleep(args.cooldown)
        r = run_single(
            binary=args.binary,
            model=args.model,
            ctx=args.ctx,
            conc=1,
            gen=parity_gen,
            prompt=prompt,
            gpu_info=gpu_info,
            gtt_limit_mib=args.gtt_limit_mib,
            step_ms_anom=CEILINGS["c1"]["step_ms_anom"],
            bench=False,
        )
        text = r["metrics"]["generated_text"]
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        outputs_map[prompt] = text
        sanity_issues = check_output_sanity(text)
        ref_mismatch = False
        if prompt in ref_data and ref_data[prompt] != text:
            ref_mismatch = True
            sanity_issues.append("GREEDY_PARITY_MISMATCH")

        ok = r["ok"] and (not r["gtt_spill"]) and (not sanity_issues) and (not ref_mismatch)
        if not ok:
            all_passed = False

        t = r["telemetry"]
        m = r["metrics"]
        print(f"\n--- Prompt {idx + 1}: {prompt!r} ---")
        print(f"  status={'PASS' if ok else 'FAIL'} | sha256={sha} | decode={m['decode_tok_s']} tok/s | "
              f"peak_gtt={t['peak_gtt_mib']} MiB | flags={r['flags'] or ['OK']} | sanity={sanity_issues or ['OK']}")
        preview = text.replace("\n", "\\n")
        print(f"  output: {preview}", flush=True)

    if args.save_parity:
        args.save_parity.parent.mkdir(parents=True, exist_ok=True)
        args.save_parity.write_text(json.dumps(outputs_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n[bench_gemma4] Saved greedy parity reference to {args.save_parity}", flush=True)

    print(f"\n[bench_gemma4] PARITY GATE: {'PASS' if all_passed else 'FAIL'}", flush=True)
    return 0 if all_passed else 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Inference-optimisation benchmark, deep-context soak, and parity harness for build/asm-gemma4-vk."
    )
    p.add_argument("--tag", type=str, default=None, help="Run name/tag for ledger.jsonl (enables bench mode).")
    p.add_argument("--reps", type=int, default=None, help="Repetitions per concurrency (default: 3 bench, 1 deep).")
    p.add_argument("--deep", action="store_true", help="Run deep-context soak (c4@plen=768, c8@plen=512 at ctx=32768).")
    p.add_argument("--parity", action="store_true", help="Run greedy parity & output sanity check on 3 fixed prompts.")
    p.add_argument("--ctx", type=int, default=32768, help="Total KV context size (default: 32768).")
    p.add_argument("--prompt-len", type=int, default=64, help="Prompt length per stream in bench mode (default: 64).")
    p.add_argument("--gen", type=int, default=None, help="Generated tokens per stream (default: 64 bench/deep, 32 parity).")
    p.add_argument("--cooldown", type=float, default=1.0, help="Cooldown pause in seconds between runs (default: 1.0).")
    p.add_argument("--gtt-limit-mib", type=float, default=512.0, help="GTT_SPILL threshold in MiB (default: 512.0).")
    p.add_argument("--binary", type=Path, default=DEFAULT_BINARY, help=f"Path to engine binary (default: {DEFAULT_BINARY}).")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"Path to .g4bin model (default: {DEFAULT_MODEL}).")
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help=f"Path to ledger.jsonl (default: {DEFAULT_LEDGER}).")
    p.add_argument("--save-parity", type=Path, default=None, help="Optional JSON path to save greedy parity outputs.")
    p.add_argument("--parity-ref", type=Path, default=None, help="Optional JSON path of reference greedy outputs to compare.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    args.reps_explicit = args.reps is not None
    if args.reps is None:
        args.reps = 3
    args.gen_explicit = args.gen is not None
    if args.gen is None:
        args.gen = 64

    if not args.deep and not args.parity and not args.tag:
        parser.error("Specify at least one mode: --tag <name>, --deep, or --parity.")

    if not args.binary.is_file():
        print(f"[bench_gemma4] ERROR: binary not found: {args.binary}", file=sys.stderr)
        return 2
    if not args.model.is_file():
        print(f"[bench_gemma4] ERROR: model not found: {args.model}", file=sys.stderr)
        return 2

    gpu_info = discover_amd_gpu()
    exit_code = 0

    with GpuLock(GPU_LOCK_PATH):
        if args.parity:
            rc = run_parity_mode(args, gpu_info)
            exit_code = exit_code or rc
        if args.deep:
            rc = run_deep_mode(args, gpu_info)
            exit_code = exit_code or rc
        if args.tag and not (args.deep and not args.parity and False):
            # If user passed --tag alone (or --tag with --parity), run bench mode.
            # If user passed --deep --tag <name>, deep mode already logged with that tag;
            # only run standard bench if --deep was not the sole mode requested.
            if not args.deep:
                rc = run_bench_mode(args, gpu_info)
                exit_code = exit_code or rc

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
