#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AI Horde all-in-one launcher for llm-asm --serve
# Edit defaults below or override via environment variables.
# Extra CLI flags (e.g. --check, --once, --nsfw, --thinking) are forwarded to horde_worker.py.
#
# Recommended VRAM profiles (RX 470 4 GiB, Nanbeige4.3-3B Q4_0):
#   Default (Q2 2x8K = 395 MiB, 100% VRAM without GTT spillover):
#     KV_MODE=q2 CTX=8192 CONC=2 ./scripts/run_horde.sh
#   Optional Q4 (dedicated GPU without desktop, 2x8K = 791 MiB):
#     KV_MODE=q4 CTX=8192 CONC=2 ./scripts/run_horde.sh
#   High concurrency Q4 (6x4K):
#     KV_MODE=q4 CTX=4096 CONC=6 ./scripts/run_horde.sh
#   High concurrency + long context Q2 (6x8K):
#     KV_MODE=q2 CTX=8192 CONC=6 ./scripts/run_horde.sh
#   Chat-only mode (accept only AI Horde Chat jobs):
#     PROMPT_JOBS=false ./scripts/run_horde.sh
# ============================================================================
MODEL_PATH="${MODEL_PATH:-models/nanbeige4.3/nanbeige4.3-3b-q4_0.nb4bin}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
CONC="${CONC:-2}"
KV_MODE="${KV_MODE:-q2}"
WORKER_NAME="${WORKER_NAME:-lilseeker}"
HORDE_MODEL="${HORDE_MODEL:-Nanbeige/Nanbeige4.3-3B}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
PROMPT_FORMAT="${PROMPT_FORMAT:-auto-chatml}"
CHAT_JOBS="${CHAT_JOBS:-true}"
PROMPT_JOBS="${PROMPT_JOBS:-true}"
ENV_FILE="${ENV_FILE:-$HOME/.config/llm-asm/horde.env}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f "$ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
fi

IS_CHECK=0
for arg in "$@"; do
    if [[ "$arg" == "--check" ]]; then
        IS_CHECK=1
        break
    fi
done

if [[ "$IS_CHECK" -eq 0 && -z "${HORDE_API_KEY:-}" ]]; then
    echo "Error: HORDE_API_KEY is not set. Define it in $ENV_FILE or export HORDE_API_KEY." >&2
    exit 2
fi

if [[ -n "${HORDE_API_KEY:-}" ]]; then
    export HORDE_API_KEY
fi

HEALTH_URL="http://127.0.0.1:${PORT}/health"
SERVER_PID=""

health_ok() {
    python3 -c '
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
' "$HEALTH_URL"
}

cleanup() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run_horde] Stopping llm-asm server (PID $SERVER_PID)..." >&2
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 0.2
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL "$SERVER_PID" 2>/dev/null || true
        fi
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}

if health_ok; then
    echo "[run_horde] Reusing running llm-asm server on $HEALTH_URL" >&2
else
    if [[ ! -x "./build/llm-asm" ]]; then
        echo "Error: ./build/llm-asm not found or not executable. Build the project first." >&2
        exit 1
    fi
    if [[ ! -f "$MODEL_PATH" ]]; then
        echo "Error: model file not found: $MODEL_PATH" >&2
        exit 1
    fi

    echo "[run_horde] Starting ./build/llm-asm on port $PORT (ctx=$CTX, conc=$CONC, kv=$KV_MODE)..." >&2
    ./build/llm-asm \
        --model "$MODEL_PATH" \
        --serve "$PORT" \
        --ctx "$CTX" \
        --conc "$CONC" \
        --kv "$KV_MODE" &
    SERVER_PID=$!
    trap cleanup EXIT INT TERM

    READY=0
    for _ in $(seq 1 60); do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "Error: llm-asm server exited unexpectedly before becoming healthy." >&2
            exit 1
        fi
        if health_ok; then
            READY=1
            break
        fi
        sleep 1
    done

    if [[ "$READY" -ne 1 ]]; then
        echo "Error: timed out waiting 60s for $HEALTH_URL" >&2
        exit 1
    fi
    echo "[run_horde] llm-asm server is healthy on $HEALTH_URL" >&2
fi

CHAT_JOBS_FLAG="--chat-jobs"
if [[ "${CHAT_JOBS,,}" == "false" || "$CHAT_JOBS" == "0" ]]; then
    CHAT_JOBS_FLAG="--no-chat-jobs"
fi

PROMPT_JOBS_FLAG="--prompt-jobs"
if [[ "${PROMPT_JOBS,,}" == "false" || "$PROMPT_JOBS" == "0" ]]; then
    PROMPT_JOBS_FLAG="--no-prompt-jobs"
fi

python3 scripts/horde_worker.py \
    --backend-url "http://127.0.0.1:${PORT}" \
    --worker-name "$WORKER_NAME" \
    --horde-model "$HORDE_MODEL" \
    --threads "$CONC" \
    --max-context-length "$CTX" \
    --max-length "$MAX_LENGTH" \
    --prompt-format "$PROMPT_FORMAT" \
    "$CHAT_JOBS_FLAG" \
    "$PROMPT_JOBS_FLAG" \
    "$@"
