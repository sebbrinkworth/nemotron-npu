#!/usr/bin/env bash
# Launch the Nemotron-NPU OpenAI server pinned under the shared NPU lock and
# a strict memory/swap cgroup scope (swap_bytes == 0 mandatory).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${NEMOTRON_ROOT:-$SCRIPT_DIR}"
BIN="$ROOT/engine/target/release/nemotron_server"
LOCK="${NEMOTRON_NPU_LOCK:-${XDG_RUNTIME_DIR:-/tmp}/nemotron-npu.lock}"
DEFAULT_MODEL="$ROOT/weights/nemotron-cascade3-h64-turbo.nnpu"
if [[ ! -f "$DEFAULT_MODEL" ]]; then
  DEFAULT_MODEL="$ROOT/weights/nemotron-cascade3.nnpu"
fi
MODEL="${NEMOTRON_MODEL:-$DEFAULT_MODEL}"
TOKENIZER="${NEMOTRON_TOKENIZER:-$ROOT/weights/tokenizer.json}"
HOST="${NEMOTRON_HOST:-127.0.0.1}"
PORT="${NEMOTRON_PORT:-8080}"
CACHE_SLOTS="${NEMOTRON_CACHE_SLOTS:-4}"
MAX_CTX="${NEMOTRON_MAX_CTX:-1048576}"
SPARSE_THRESHOLD="${NEMOTRON_SPARSE_THRESHOLD:-32768}"
SPARSE_PAGES="${NEMOTRON_SPARSE_PAGES:-256}"
KV_BUDGET_MB="${NEMOTRON_KV_BUDGET_MB:-3600}"
SPEC_DRAFT="${NEMOTRON_SPEC_DRAFT:-5}"
DISK_CACHE_DIR="${NEMOTRON_DISK_CACHE_DIR:-$HOME/.cache/nemotron-npu/prefix_cache}"
DISK_CACHE_GB="${NEMOTRON_DISK_CACHE_GB:-8}"
POWER_MODE="${NEMOTRON_POWER_MODE:-auto}"
PREFILL_BACKEND="${NEMOTRON_PREFILL_BACKEND:-npu}"

if [[ ! -x "$BIN" ]]; then
  echo "start_nemotron_server.sh: missing binary $BIN (build with cargo build --release)" >&2
  exit 1
fi
touch "$LOCK"
export NEMOTRON_SPIN_US="${NEMOTRON_SPIN_US:-1500}"

exec flock "$LOCK" \
  systemd-run --user --scope --quiet \
    -p MemoryHigh=20G \
    -p MemoryMax=23G \
    -p MemorySwapMax=0 \
    -p IOWeight=20 \
    -- "$BIN" \
      --model "$MODEL" \
      --tokenizer "$TOKENIZER" \
      --host "$HOST" \
      --port "$PORT" \
      --cache-slots "$CACHE_SLOTS" \
      --max-ctx "$MAX_CTX" \
      --kv-budget-mb "$KV_BUDGET_MB" \
      --sparse-threshold "$SPARSE_THRESHOLD" \
      --sparse-pages "$SPARSE_PAGES" \
      --disk-cache-dir "$DISK_CACHE_DIR" \
      --disk-cache-gb "$DISK_CACHE_GB" \
      --spec-draft "$SPEC_DRAFT" \
      --power-mode "$POWER_MODE" \
      --prefill-backend "$PREFILL_BACKEND" \
      "$@"
