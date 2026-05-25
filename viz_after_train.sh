#!/usr/bin/env bash
# Run value-curve viz on every saved checkpoint at a step multiple of $INTERVAL.
# Designed to be run after training stops, so there is no GPU contention with
# the trainer.
#
# Usage:
#   bash viz_after_train.sh <exp_dir> <config_path> [interval]
# Example:
#   bash viz_after_train.sh \
#     data/exps/viva-AlohaCof-N3T9C4-0513.1024 \
#     config/train_repro_coffee.yaml \
#     500

set -e

EXP_DIR="${1:?need exp_dir}"
CONFIG="${2:?need config path}"
INTERVAL="${3:-500}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PY="/vePFS-East/comp_robot/shock/conda_envs/viva/bin/python"

cd "$SCRIPT_DIR"

echo "Looking for checkpoints in $EXP_DIR at step multiples of $INTERVAL..."
shopt -s nullglob
ran=0
for ckpt in $(ls -d "$EXP_DIR"/checkpoint_step_* 2>/dev/null | sort -V); do
    name="$(basename "$ckpt")"
    # Strip optional _epochN suffix
    step_str="$(echo "$name" | sed -E 's/checkpoint_step_([0-9]+).*/\1/')"
    step=$((10#$step_str))
    if (( step == 0 )) || (( step % INTERVAL != 0 )); then
        continue
    fi
    out="$EXP_DIR/value_curves_step${step}.png"
    if [[ -f "$out" ]]; then
        echo "  skip step $step (PNG exists)"
        continue
    fi
    echo "  viz step $step → $out"
    CUDA_VISIBLE_DEVICES=0 $PY "$SCRIPT_DIR/visualize_value_curves_lerobot.py" \
        --config "$CONFIG" \
        --checkpoint "$ckpt" \
        --episode_ids 0 10 25 \
        --frame_stride 30 \
        --num_inference_steps 10 \
        --batch_size 4 \
        --out "$out" \
        2>&1 | tail -8
    ran=$((ran+1))
done

echo "Done — produced $ran new PNG(s)."
