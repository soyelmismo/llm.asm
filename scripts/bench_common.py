#!/usr/bin/env python3
"""Shared benchmark & hardware telemetry helpers for llm-asm harnesses.

Centralizes:
  - GpuLock (fcntl.flock exclusive lock on /tmp/gemma4-gpu.lock)
  - read_sysfs_text, discover_amd_gpu, parse_dpm_mhz, sample_amd_hw
  - get_git_info
  - check_text_coherence (forbidden tokens + word/shingle/line/char-block loop checks)
  - append_ledger
"""

from __future__ import annotations

import datetime
import fcntl
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

GPU_LOCK_PATH = Path("/tmp/gemma4-gpu.lock")

RE_DPM_ACTIVE = re.compile(r"^\s*\d+:\s+(\d+)\s*Mhz\s*\*", re.IGNORECASE)
RE_DPM_ALL = re.compile(r"^\s*\d+:\s+(\d+)\s*Mhz", re.IGNORECASE)
RE_PROC_KB = re.compile(r"^(VmRSS|VmHWM):\s+(\d+)\s+kB", re.MULTILINE)

DEFAULT_FORBIDDEN_TOKENS = ("<pad>", "<unused", "<unk>")


class GpuLock:
    """Exclusive process lock on /tmp/gemma4-gpu.lock using fcntl.flock."""

    def __init__(self, lock_path: Path = GPU_LOCK_PATH, tag: str = "bench") -> None:
        self.lock_path = lock_path
        self.tag = tag
        self._fp: Any = None

    def __enter__(self) -> "GpuLock":
        self._fp = open(self.lock_path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"[{self.tag}] Waiting for GPU lock {self.lock_path}...",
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


def read_sysfs_text(path: Path) -> str | None:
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
        vendor = (read_sysfs_text(cand / "vendor") or "").lower()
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

    vram_total_raw = read_sysfs_text(chosen / "mem_info_vram_total")
    vram_total_mib = (
        round(int(vram_total_raw) / (1024 * 1024), 2)
        if vram_total_raw and vram_total_raw.isdigit()
        else None
    )

    return {
        "device_dir": chosen,
        "hwmon_temp": hwmon_temp,
        "vram_total_mib": vram_total_mib,
        "vendor": read_sysfs_text(chosen / "vendor"),
        "device": read_sysfs_text(chosen / "device"),
    }


def parse_dpm_mhz(text: str | None) -> tuple[int | None, int | None]:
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


def sample_amd_hw(
    gpu_info: dict[str, Any],
    proc_pid: int | None = None,
    *,
    include_proc_keys: bool = False,
) -> dict[str, Any]:
    """Read current VRAM, GTT, SCLK, MCLK, temperature (and optional process RSS/HWM)."""
    dev: Path | None = gpu_info.get("device_dir")
    out: dict[str, Any] = {
        "vram_used_mib": None,
        "gtt_used_mib": None,
        "sclk_mhz": None,
        "mclk_mhz": None,
        "temp_c": None,
    }
    if dev is not None:
        vram_raw = read_sysfs_text(dev / "mem_info_vram_used")
        gtt_raw = read_sysfs_text(dev / "mem_info_gtt_used")
        sclk_mhz, _ = parse_dpm_mhz(read_sysfs_text(dev / "pp_dpm_sclk"))
        mclk_mhz, _ = parse_dpm_mhz(read_sysfs_text(dev / "pp_dpm_mclk"))
        temp_path: Path | None = gpu_info.get("hwmon_temp")
        temp_raw = read_sysfs_text(temp_path) if temp_path else None

        out["vram_used_mib"] = (
            round(int(vram_raw) / (1024 * 1024), 2) if vram_raw and vram_raw.isdigit() else None
        )
        out["gtt_used_mib"] = (
            round(int(gtt_raw) / (1024 * 1024), 2) if gtt_raw and gtt_raw.isdigit() else None
        )
        out["sclk_mhz"] = sclk_mhz
        out["mclk_mhz"] = mclk_mhz
        out["temp_c"] = (
            round(int(temp_raw) / 1000.0, 1) if temp_raw and temp_raw.lstrip("-").isdigit() else None
        )

    if proc_pid is not None or include_proc_keys:
        out["rss_mib"] = None
        out["hwm_mib"] = None
        if proc_pid is not None:
            st = read_sysfs_text(Path(f"/proc/{proc_pid}/status"))
            if st:
                for k, val_s in RE_PROC_KB.findall(st):
                    mib = round(int(val_s) / 1024.0, 2)
                    if k == "VmRSS":
                        out["rss_mib"] = mib
                    elif k == "VmHWM":
                        out["hwm_mib"] = mib
    return out


def get_git_info(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return (short_commit_hash, is_dirty)."""
    cwd = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except Exception:
        dirty = False
    return commit, dirty


def check_text_coherence(
    text: str,
    *,
    forbidden_tokens: tuple[str, ...] = DEFAULT_FORBIDDEN_TOKENS,
    word_loop_label: str = "CONSECUTIVE_WORD_LOOP",
    include_shingle_detail: bool = True,
    check_lines: bool = True,
    check_char_blocks: bool = True,
) -> list[str]:
    """Check generated output for forbidden special tokens and degenerate repetition loops."""
    issues: list[str] = []
    stripped = (text or "").strip()
    if not stripped:
        return ["EMPTY_OUTPUT"]

    lower = stripped.lower()
    for bad in forbidden_tokens:
        if bad in lower:
            issues.append(f"FORBIDDEN_TOKEN({bad})")

    # 1. Consecutive identical word repetition (>= 4 in a row)
    words = re.findall(r"\S+", stripped)
    consec = 1
    for i in range(1, len(words)):
        if words[i].lower() == words[i - 1].lower():
            consec += 1
            if consec >= 4:
                issues.append(f"{word_loop_label}({words[i]})")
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
                issues.append(f"SHINGLE_LOOP({' '.join(sh)})" if include_shingle_detail else "SHINGLE_LOOP")
                break

    # 3. Repeated non-empty line (>= 3 occurrences)
    if check_lines:
        lines = [ln.strip().lower() for ln in stripped.splitlines() if len(ln.strip()) >= 8]
        line_counts: dict[str, int] = {}
        for ln in lines:
            line_counts[ln] = line_counts.get(ln, 0) + 1
            if line_counts[ln] >= 3:
                issues.append("LINE_LOOP")
                break

    # 4. Character-level tail loop (same 10+ char block repeated >= 3 times consecutively)
    if check_char_blocks and re.search(r"(.{10,}?)\1\1", stripped):
        issues.append("CHAR_BLOCK_LOOP")

    return issues


def append_ledger(ledger_path: Path, record: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
