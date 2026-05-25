#!/usr/bin/env bash
# End-to-end pipeline:
#   1. Extract per-frame milestone boundaries from ALOHA coffee via Qwen3-VL-Plus
#   2. Train ViVa on those real stage labels
#   3. Render value curves on the same 3 episodes for comparison

set -e

if [[ -z "$DASHSCOPE_API_KEY" ]]; then
    echo "ERROR: DASHSCOPE_API_KEY not set in env"; exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

EXP_NAME="viva-AlohaCofMS-N3T9C4-0514.0217"
EXP_DIR="./data/exps/${EXP_NAME}"
CONFIG_PATH="./config/train_repro_coffee_milestones.yaml"
JSONL="${EXP_DIR}/milestones_aloha_coffee.jsonl"
LOG_FILE="${EXP_DIR}/train.log"
TMUX_SESSION="train_milestone_aloha"
COFFEE_TASK="Place the coffee capsule inside the capsule container, then place the cup onto the center of the cup tray, then push the 'Hot Water' and 'Travel Mug' buttons."
PY="/vePFS-East/comp_robot/shock/conda_envs/viva/bin/python"

mkdir -p "$EXP_DIR"

echo "=========================================="
echo "Step 1/3 — extract milestones via Qwen3-VL-Plus"
echo "  → $JSONL"
echo "=========================================="

if [[ ! -s "$JSONL" ]] || [[ "$(wc -l < "$JSONL")" -lt 50 ]]; then
    $PY extract_milestones_aloha.py \
        --dataset_root "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee" \
        --task "$COFFEE_TASK" \
        --num_frames 10 \
        --workers 4 \
        --out "$JSONL"
else
    echo "  (already have $(wc -l < "$JSONL") rows; skipping)"
fi

echo ""
echo "=========================================="
echo "Step 2/3 — train ViVa with real per-frame stage labels"
echo "  Tmux session: $TMUX_SESSION"
echo "  Log:          $LOG_FILE"
echo "=========================================="

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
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
echo "Training started. After it ends, render value curves with:"
echo "  bash viz_after_train.sh $EXP_DIR $CONFIG_PATH 500"
