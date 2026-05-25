#!/usr/bin/env bash
# Run the 3-viz ablation suite (pred_vs_gt + image_ablation + full_blind) on each
# checkpoint of the TaskA dual-slope V1ms run.  Existing checkpoints (step_500,
# step_1000, step_1500) are processed immediately; step_3241 is waited for.
set -u

MM=/vePFS-East/comp_robot/zundong/MM/ViVa
EXP=$MM/data/exps/viva-TaskA-DS-V1ms-bs192-1ep-0524
VIZ=$EXP/viz
LOG=$EXP/viz_queue.log
CFG=$MM/config/train_viva-TaskA-DS-V1ms-bs192-1ep.yaml
T5=$MM/data/exps/sim-TA0509-prep-0520.0850/t5_task_a_0509v2.pt
TASKA=/vePFS-East/comp_robot/zundong/Task_A/base/base/2026-05-09-v2
PY=/root/shock/conda_envs/viva/bin/python

mkdir -p "$VIZ"
echo "$(date '+%F %T')  viz queue starting" | tee -a "$LOG"

run_viz_suite() {
    local step=$1
    local ckpt=$EXP/checkpoint_step_$step
    if [[ ! -f $ckpt/model.safetensors ]]; then
        echo "$(date '+%F %T')  ERROR: $ckpt/model.safetensors missing" | tee -a "$LOG"
        return 1
    fi
    echo "$(date '+%F %T')  --- viz suite for step_$step ---" | tee -a "$LOG"
    cd "$MM"

    echo "$(date '+%F %T')  step_$step pred_vs_gt" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=0 "$PY" viz_taska_pred_vs_gt.py \
        --config "$CFG" --checkpoint "$ckpt" \
        --taska_root "$TASKA" --t5_path "$T5" \
        --episode 0 --frame_stride 50 --num_inference_steps 10 --batch_size 2 --fps 10 \
        --title "Task_A 0509-v2 ep0 — DS V1ms step_$step (dual-slope GT)" \
        --out "$VIZ/ep000_step$step.pred_vs_gt.mp4" >> "$LOG" 2>&1

    echo "$(date '+%F %T')  step_$step image_ablation" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=0 "$PY" viz_taska_image_ablation.py \
        --config "$CFG" --checkpoint "$ckpt" \
        --taska_root "$TASKA" --t5_path "$T5" \
        --episode 0 --frame_stride 50 --num_inference_steps 10 --batch_size 2 --fps 10 \
        --out "$VIZ/ep000_step$step.image_ablation.mp4" >> "$LOG" 2>&1

    echo "$(date '+%F %T')  step_$step full_blind" | tee -a "$LOG"
    CUDA_VISIBLE_DEVICES=0 "$PY" viz_taska_image_ablation.py \
        --config "$CFG" --checkpoint "$ckpt" \
        --taska_root "$TASKA" --t5_path "$T5" \
        --episode 0 --frame_stride 50 --num_inference_steps 10 --batch_size 2 --fps 10 \
        --zero_state \
        --out "$VIZ/ep000_step$step.full_blind_ablation.mp4" >> "$LOG" 2>&1

    grep -E "MAE.*real|MAE.*blind|mean.*real" "$LOG" | tail -6 | tee -a "$LOG"
}

# Process existing checkpoints immediately
for STEP in 500 1000 1500; do
    run_viz_suite "$STEP"
done

# Wait for step_3241 (final), poll every 2 min
echo "$(date '+%F %T')  waiting for step_3241 ..." | tee -a "$LOG"
while [[ ! -f "$EXP/checkpoint_step_3241/model.safetensors" ]]; do
    sleep 120
done
sleep 30   # let the save finish flushing
run_viz_suite 3241

echo "$(date '+%F %T')  all viz done" | tee -a "$LOG"
