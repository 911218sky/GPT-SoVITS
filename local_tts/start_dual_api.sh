#!/usr/bin/env bash
# Dual-GPU requires TWO api_v2 processes (two ports). A single API with
# CUDA_VISIBLE_DEVICES=0,1 still only uses cuda:0 — TTS has one device, no DP.
# Does not kill an already-running single API — refuse if ports busy unless --force.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ROLE="真人男"
PORT0=9880
PORT1=9881
GPU0=0
GPU1=1
FORCE=0
LOG_DIR="$PROJECT_ROOT/local_tts/output"

usage() {
  cat <<'EOF'
Usage: ./local_tts/start_dual_api.sh [--role ROLE] [--port0 9880] [--port1 9881] [--gpu0 0] [--gpu1 1] [--force]

Starts two GPT-SoVITS APIs:
  GPU0 -> 127.0.0.1:PORT0
  GPU1 -> 127.0.0.1:PORT1

Env CUDA_VISIBLE_DEVICES is set per process. Pass-through host env via host_*.env if present.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --role) ROLE="$2"; shift 2 ;;
    --port0) PORT0="$2"; shift 2 ;;
    --port1) PORT1="$2"; shift 2 ;;
    --gpu0) GPU0="$2"; shift 2 ;;
    --gpu1) GPU1="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"

port_busy() {
  local port="$1"
  if command -v ss >/dev/null 2>&1; then
    ss -ltn "sport = :$port" 2>/dev/null | grep -q ":$port"
  else
    curl -sf -o /dev/null --connect-timeout 1 "http://127.0.0.1:${port}/docs"
  fi
}

if port_busy "$PORT0" || port_busy "$PORT1"; then
  if [[ "$FORCE" -ne 1 ]]; then
    echo "Port $PORT0 and/or $PORT1 already in use. Stop existing APIs first, or pass --force." >&2
    exit 1
  fi
  echo "--force: stopping existing api_v2 / start_api ..."
  pkill -f 'api_v2.py' 2>/dev/null || true
  pkill -f 'local_tts.start_api' 2>/dev/null || true
  sleep 2
fi

start_one() {
  local gpu="$1" port="$2" log="$3"
  echo "Starting API role=$ROLE GPU=$gpu port=$port -> $log"
  # Each child must see only one physical GPU as cuda:0
  nohup env CUDA_VISIBLE_DEVICES="$gpu" GPT_SOVITS_API_PORT="$port" \
    "$SCRIPT_DIR/start_api.sh" --role "$ROLE" --port "$port" \
    >"$log" 2>&1 &
  echo $! >"${log}.pid"
}

start_one "$GPU0" "$PORT0" "$LOG_DIR/start_api_dual_gpu${GPU0}_p${PORT0}.log"
start_one "$GPU1" "$PORT1" "$LOG_DIR/start_api_dual_gpu${GPU1}_p${PORT1}.log"

wait_ready() {
  local port="$1"
  local i
  for i in $(seq 1 90); do
    if curl -sf -o /dev/null "http://127.0.0.1:${port}/docs"; then
      echo "API ready http://127.0.0.1:${port}"
      return 0
    fi
    sleep 2
  done
  echo "API on port $port failed to become ready" >&2
  return 1
}

wait_ready "$PORT0"
wait_ready "$PORT1"
echo "Dual API up: GPU$GPU0->$PORT0 , GPU$GPU1->$PORT1"
