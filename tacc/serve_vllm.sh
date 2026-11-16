#!/bin/bash
# TACC version of scripts/serve_vllm.sh: serve the model with vLLM (Apptainer) on this node, in the background.
# usage: [MAX_MODEL_LEN=131072] tacc/serve_vllm.sh [start|stop|status]      (default: start)
#   start: launches vLLM on $VLLM_GPUS and waits until it answers (5-15 min), or exits 1 if it dies.
#   Same model, served names, reasoning parser and TP as scripts/serve_vllm.sh. Weights must already
#   be downloaded (tacc/setup.sh model); runs offline.
# Log: .hf_cache/logs/qwen36_vllm_<host>.log
set -e
source "$(dirname "$0")/env.sh"
CMD=${1:-start}
LOG=$HF/logs/qwen36_vllm_$(hostname -s).log
PIDFILE=$HF/logs/qwen36_vllm_$(hostname -s).pid
up() { curl -sf "$VLLM_URL/models" >/dev/null 2>&1; }

case $CMD in
status)
  up && echo "vLLM up at $VLLM_URL" || { echo "vLLM not answering at $VLLM_URL"; exit 1; } ;;
stop)
  [ -f "$PIDFILE" ] && kill "$(cat "$PIDFILE")" 2>/dev/null || true
  pkill -u "$USER" -f "vllm serve" 2>/dev/null || true
  rm -f "$PIDFILE"; echo "vLLM stopped" ;;
start)
  if up; then echo "vLLM already up at $VLLM_URL"; exit 0; fi
  # vLLM makes Unix sockets in $TMPDIR; their paths must be < 108 chars, so use a short node-local dir, not $WORK.
  VLLM_TMP=/tmp/${USER}_vllm
  mkdir -p "$HF/home" "$HF/logs" "$VLLM_TMP"
  echo "=== $(date '+%F %T') start: GPUs $VLLM_GPUS, TP $VLLM_TP, context $MAX_MODEL_LEN, extra: $VLLM_EXTRA_ARGS" >> "$LOG"
  nohup apptainer exec --nv --cleanenv --home "$HF/home" "${BINDS[@]}" "$VLLM_SIF" \
    env CUDA_VISIBLE_DEVICES="$VLLM_GPUS" HF_HOME="$HF" HF_HUB_OFFLINE=1 TMPDIR="$VLLM_TMP" \
    XDG_CACHE_HOME="$HF/home/.cache" VLLM_CACHE_ROOT="$HF/home/.cache/vllm" \
    "${COMPAT[@]}" vllm serve "$MODEL" --served-model-name default "$MODEL" --reasoning-parser qwen3 \
      --tensor-parallel-size "$VLLM_TP" --max-model-len "$MAX_MODEL_LEN" --host 127.0.0.1 --port "$VLLM_PORT" \
      $VLLM_EXTRA_ARGS >> "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  echo "starting vLLM (pid $(cat "$PIDFILE")); log: $LOG"
  for _ in $(seq 1 ${VLLM_WAIT_MIN:-30}); do
    for _ in 1 2 3 4 5 6; do
      up && { echo "vLLM up at $VLLM_URL"; exit 0; }
      kill -0 "$(cat "$PIDFILE")" 2>/dev/null || { echo "vLLM exited; last log lines:"; tail -n 30 "$LOG"; exit 1; }
      sleep 10
    done
  done
  echo "vLLM not up after ${VLLM_WAIT_MIN:-30} min; see $LOG"; exit 1 ;;
*) echo "usage: $0 [start|stop|status]"; exit 2 ;;
esac
