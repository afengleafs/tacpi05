#!/usr/bin/env bash
# Ablation: tactile_loss_weight = 1.0 (aux loss equally weighted with action loss).
# Tests the high-weight regime where tactile prediction competes with action prediction
# for gradient budget.
#
# Override any flag from the command line, e.g.:
#   ./scripts/train_ablation_tlw_1.sh --steps 1000 --batch-size 4

set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"

PYTHON="${PYTHON:-.venv/bin/python}"

SAVE_DIR=outputs/ablation_tlw_1
LOG_DIR="$SAVE_DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train_$(date +%Y%m%d_%H%M%S).log"

echo "GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Log: $LOG_FILE"

"$PYTHON" -u train_vtds.py \
    --steps 30000 \
    --batch-size 32 \
    --num-workers 4 \
    --peak-lr 2.5e-5 \
    --decay-lr 2.5e-6 \
    --warmup-steps 1000 \
    --decay-steps 30000 \
    --log-freq 20 \
    --save-freq 5000 \
    --save-dir "$SAVE_DIR" \
    --tactile-loss-weight 1.0 \
    --seed 1000 \
    "$@" \
    2>&1 | tee "$LOG_FILE"
