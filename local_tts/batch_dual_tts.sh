#!/usr/bin/env bash
# Dual-GPU novel TTS via two APIs (default 9880 + 9881), then optional finish_audio.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="$SCRIPT_DIR/.venv"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "Missing local_tts/.venv — run $SCRIPT_DIR/setup_uv.sh first" >&2
  exit 1
fi

# Optional host lock
if [[ -f "$SCRIPT_DIR/host_sbplab-2080ti-x2.env" ]]; then
  # shellcheck disable=SC1091
  . "$SCRIPT_DIR/host_sbplab-2080ti-x2.env"
elif [[ -f "$PROJECT_ROOT/local_tts/host_sbplab-2080ti-x2.env" ]]; then
  # shellcheck disable=SC1091
  . "$PROJECT_ROOT/local_tts/host_sbplab-2080ti-x2.env"
fi

export PYTHONPATH="$ENV_DIR/lib/python3.10/site-packages:$PROJECT_ROOT:$SCRIPT_DIR:$PROJECT_ROOT/.venv/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_ROOT"

FINISH=0
FINISH_ARGS=()
PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --finish)
      FINISH=1
      shift
      ;;
    --finish-args)
      # remaining forwarded to finish_audio after --
      shift
      FINISH_ARGS+=("$@")
      break
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

"$ENV_DIR/bin/python" -m local_tts.batch_dual_tts "${PASS_ARGS[@]}"

if [[ "$FINISH" -eq 1 ]]; then
  # Discover output-dir from args if present
  OUT=""
  for i in "${!PASS_ARGS[@]}"; do
    if [[ "${PASS_ARGS[$i]}" == "--output-dir" ]]; then
      OUT="${PASS_ARGS[$((i + 1))]}"
      break
    fi
  done
  if [[ -z "$OUT" ]]; then
    echo "--finish needs --output-dir in the batch args" >&2
    exit 2
  fi
  "$SCRIPT_DIR/finish_audio.sh" all --input "$OUT" --max-size-mb 4096 "${FINISH_ARGS[@]}"
fi
