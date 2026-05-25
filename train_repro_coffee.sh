#!/usr/bin/env bash
# Single-GPU training: ViVa pipeline reproduction on aloha_static_coffee
# with idea.md staged value supervision (N=3, T1=9, T2=4).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

EXP_NAME="viva-AlohaCof-N3T9C4-0513.1024"
CONFIG_PATH="./config/train_repro_coffee.yaml"
EXP_DIR="./data/exps/${EXP_NAME}"
LOG_FILE="${EXP_DIR}/train.log"
TMUX_SESSION="train_repro_coffee"

mkdir -p "$EXP_DIR"

echo "=========================================="
echo "ViVa-on-ALOHA-coffee training (single GPU)"
echo "=========================================="
echo "Config:           $CONFIG_PATH"
echo "Exp dir:          $EXP_DIR"
echo "Log:              $LOG_FILE"
echo "GPU:              0  (others taken by another user)"
echo "Tmux session:     $TMUX_SESSION"
echo "=========================================="

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true

# 7500s ≈ 2h05m wall clock; SIGTERM first so trainer can exit, then SIGKILL after 60s.
tmux new-session -d -s "$TMUX_SESSION" bash -c "
cd \"$SCRIPT_DIR\" && \
CUDA_VISIBLE_DEVICES=0 timeout --signal=TERM --kill-after=60s 7500s \
/vePFS-East/comp_robot/shock/conda_envs/viva/bin/accelerate launch \
    --num_processes 1 \
    --mixed_precision bf16 \
    train.py \
    --config $CONFIG_PATH \
    --checkpoint_dir $EXP_DIR \
    2>&1 | tee $LOG_FILE
"

echo ""
echo "Training started in tmux session: $TMUX_SESSION"
echo "Attach:  tmux attach -t $TMUX_SESSION"
echo "Monitor: tail -f $LOG_FILE"
echo ""
echo "After training stops, render value curves with:"
echo "  bash viz_after_train.sh $EXP_DIR $CONFIG_PATH 500"
