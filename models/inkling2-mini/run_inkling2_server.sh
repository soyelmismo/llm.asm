#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SERVER_BIN="${SERVER_BIN:-/home/rot/llama.cpp/build/bin/llama-server}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/inkling2-mini/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf}"
LOCK_FILE="${GPU_LOCK_FILE:-/tmp/gemma4-gpu.lock}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX_SIZE="${CTX_SIZE:-32768}"
N_PARALLEL="${N_PARALLEL:-4}"
[[ "$CTX_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "[run_inkling2_server] ERROR: CTX_SIZE must be a positive integer: $CTX_SIZE" >&2; exit 2; }
[[ "$N_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo "[run_inkling2_server] ERROR: N_PARALLEL must be a positive integer: $N_PARALLEL" >&2; exit 2; }
CTX_PER_SLOT="${CTX_PER_SLOT:-$((CTX_SIZE / N_PARALLEL))}"
[[ "$CTX_PER_SLOT" =~ ^[1-9][0-9]*$ ]] || { echo "[run_inkling2_server] ERROR: CTX_PER_SLOT must be > 0 (got $CTX_PER_SLOT from ctx=$CTX_SIZE, np=$N_PARALLEL)" >&2; exit 2; }
REASONING_FORMAT="${REASONING_FORMAT:-auto}"
REASONING_EFFORT="${REASONING_EFFORT:-low}"
REASONING_BUDGET="${REASONING_BUDGET:--1}"

if [ ! -x "$SERVER_BIN" ]; then
  echo "[run_inkling2_server] ERROR: llama-server binary not found or not executable: $SERVER_BIN" >&2
  exit 2
fi
if [ ! -f "$MODEL_PATH" ]; then
  echo "[run_inkling2_server] ERROR: model file not found: $MODEL_PATH" >&2
  exit 2
fi

# Exclusive GPU lock (non-blocking) without truncating before lock acquisition
exec 9<>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[run_inkling2_server] ERROR: GPU lock $LOCK_FILE is currently held by another process." >&2
  exit 1
fi
: > "$LOCK_FILE"
printf 'pid=%s started_utc=%s\n' "$$" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >&9

# Initial RX 470 VRAM / GTT telemetry readout
DRM_DEV="/sys/class/drm/card0/device"
if [ -f "$DRM_DEV/mem_info_vram_used" ] && [ -f "$DRM_DEV/mem_info_gtt_used" ]; then
  VRAM_MIB=$(awk '{printf "%.1f", $1/1048576}' "$DRM_DEV/mem_info_vram_used")
  GTT_MIB=$(awk '{printf "%.1f", $1/1048576}' "$DRM_DEV/mem_info_gtt_used")
  echo "[run_inkling2_server] Pre-launch RX 470: vram_used=${VRAM_MIB} MiB, gtt_used=${GTT_MIB} MiB"
fi

echo "[run_inkling2_server] Launching Inkling-2-Mini IQ2_S (r8-vk-nostreamk) on http://${HOST}:${PORT} (ctx=${CTX_SIZE}, np=${N_PARALLEL}, per_slot=${CTX_PER_SLOT})"

export GGML_VK_DISABLE_STREAM_K=1

exec "$SERVER_BIN" \
  -m "$MODEL_PATH" \
  --fit off \
  -c "$CTX_SIZE" \
  -np "$N_PARALLEL" \
  -kvu \
  --kv-unified-per-slot "$CTX_PER_SLOT" \
  --cont-batching \
  -fa on \
  -ctk q4_0 \
  -ctv q4_0 \
  -b 512 \
  -ub 128 \
  -t 4 \
  -tb 4 \
  -ngl 99 \
  --no-op-offload \
  --poll 100 \
  --cache-ram 1024 \
  --cache-reuse 0 \
  --reasoning-format "$REASONING_FORMAT" \
  --reasoning-effort "$REASONING_EFFORT" \
  --reasoning-budget "$REASONING_BUDGET" \
  --metrics \
  --slots \
  --host "$HOST" \
  --port "$PORT" \
  -ot 'token_embd\.weight=CPU,blk\.([0-5]|10|15|16|17|18|19|20|21|22|23)\.ffn_.*_exps=CPU,blk\.11\.ffn_down_exps=CPU' \
  "$@"
