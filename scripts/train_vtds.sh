#!/usr/bin/env bash
# Launch PI05Tac training on vtds with the lerobot-aligned defaults.
#
# Override any flag from the command line, e.g.:
#   ./scripts/train_vtds.sh --steps 1000 --batch-size 4
#   ./scripts/train_vtds.sh --tactile-loss-weight 0.05
#   ./scripts/train_vtds.sh --no-freeze-vlm   # full fine-tune (needs >=80 GB GPU)

set -euo pipefail

cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

PYTHON="${PYTHON:-.venv/bin/python}"

LOG_DIR=outputs/pi05_tac_vtds/logs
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
    --save-dir outputs/pi05_tac_vtds \
    --tactile-loss-weight 0.5 \
    --seed 1000 \
    "$@" \
    2>&1 | tee "$LOG_FILE"
