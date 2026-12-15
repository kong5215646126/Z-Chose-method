#!/bin/bash
# Sweep all three models through Phase 0 sequentially on one GPU.
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase0_all.sh
set -euo pipefail
cd /data/sdb2/kdl/Z-Chose-method
source /data/sdb2/kdl/miniconda3/bin/activate Qwen_FineTuing

LOGDIR=results/phase0/runner_logs
mkdir -p "$LOGDIR"
STAMP=$(date +%Y%m%d_%H%M%S)

for M in qwen2.5-7b llama3.1-8b gemma2-9b; do
  echo "===== $(date -Is) starting sweep for $M ====="
  python -m src.phase0.run_experiment \
      --config src/phase0/config.yaml \
      --model "$M" --sweep \
      > "$LOGDIR/${M}_${STAMP}.log" 2>&1
  echo "===== $(date -Is) finished $M ====="
done

echo "===== all models done at $(date -Is) ====="
