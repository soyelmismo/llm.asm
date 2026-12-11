#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# AI Horde all-in-one launcher for llm-asm --serve
# Edit defaults below or override via environment variables.
# Extra CLI flags (e.g. --check, --once, --nsfw) are forwarded to horde_worker.py.
# ============================================================================
MODEL_PATH="${MODEL_PATH:-models/nanbeige4.3/nanbeige4.3-3b-q4_0.nb4bin}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
CONC="${CONC:-6}"
KV_MODE="${KV_MODE:-q2}"
WORKER_NAME="${WORKER_NAME:-lilseeker}"
HORDE_MODEL="${HORDE_MODEL:-Nanbeige/Nanbeige4.3-3B}"
MAX_LENGTH="${MAX_LENGTH:-512}"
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

if [[ -z "${HORDE_API_KEY:-}" ]]; then
    echo "Error: HORDE_API_KEY is not set. Define it in $ENV_FILE or export HORDE_API_KEY." >&2
    exit 2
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

python3 scripts/horde_worker.py \
    --backend-url "http://127.0.0.1:${PORT}" \
    --api-key "$HORDE_API_KEY" \
    --worker-name "$WORKER_NAME" \
    --horde-model "$HORDE_MODEL" \
    --threads "$CONC" \
    --max-context-length "$CTX" \
    --max-length "$MAX_LENGTH" \
    "$@"
