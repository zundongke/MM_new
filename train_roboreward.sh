#!/usr/bin/env bash
# Training script for ViVa on RoboReward (per-episode reward 1..5).
# Future-state loss is forced to 0 because RoboReward has no robot state.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

EXP_NAME="viva-RR-N2T1.50T2.25-0513.0344"
CONFIG_PATH="./config/train_roboreward.yaml"
EXP_DIR="./data/exps/${EXP_NAME}"
LOG_FILE="${EXP_DIR}/train.log"
TMUX_SESSION="train_roboreward"

mkdir -p "$EXP_DIR"

echo "=========================================="
echo "VivaModel Training - RoboReward"
echo "=========================================="
echo "Config:           $CONFIG_PATH"
echo "Exp dir:          $EXP_DIR"
echo "Log:              $LOG_FILE"
echo "GPUs:             0,1,2,3,4,5,7 (skipping 6 — in use)"
echo "Tmux session:     $TMUX_SESSION"
echo "=========================================="

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true

# 7500s ≈ 2h05m wall clock; SIGTERM first so trainer can exit, then SIGKILL after 60s.
tmux new-session -d -s "$TMUX_SESSION" bash -c "
cd \"$SCRIPT_DIR\" && \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,7 timeout --signal=TERM --kill-after=60s 7500s \
/vePFS-East/comp_robot/shock/conda_envs/viva/bin/accelerate launch \
    --num_processes 7 \
    --mixed_precision bf16 \
    train.py \
    --config $CONFIG_PATH \
    --checkpoint_dir $EXP_DIR \
    --loss_weight_future_state 0.0 \
    2>&1 | tee $LOG_FILE
"

echo ""
echo "Training started in tmux session: $TMUX_SESSION"
echo "Attach:  tmux attach -t $TMUX_SESSION"
echo "Monitor: tail -f $LOG_FILE"
