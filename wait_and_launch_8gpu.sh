#!/usr/bin/env bash
# Poll every 60s; when all 8 GPUs report util < 5% AND > 90 GB free,
# launch V1ms bs=192 1-epoch training on all of them.
set -u

MM=/vePFS-East/comp_robot/zundong/MM/ViVa
CONFIG=$MM/config/train_viva-AlohaCofSES-V1ms-bs192-1ep.yaml
EXP_DIR=$MM/data/exps/viva-AlohaCofSES-V1ms-bs192-1ep-0522
LOG=$EXP_DIR/train.log
WAIT_LOG=$EXP_DIR/wait.log
mkdir -p "$EXP_DIR"

check_all_idle() {
    # Return 0 if every GPU has util<5 AND mem.free>90000 MiB
    local out
    out=$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    local n_idle=0
    while IFS=', ' read -r mfree util; do
        mfree=${mfree// /}
        util=${util// /}
        if [[ "$util" -lt 5 && "$mfree" -gt 90000 ]]; then
            n_idle=$((n_idle + 1))
        fi
    done <<< "$out"
    [[ "$n_idle" -eq 8 ]]
}

echo "$(date '+%F %T')  Waiting for 8 idle H20s ..." | tee -a "$WAIT_LOG"
while ! check_all_idle; do
    sleep 60
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader >> "$WAIT_LOG"
    echo "  ----" >> "$WAIT_LOG"
done

echo "$(date '+%F %T')  All 8 GPUs idle — launching training" | tee -a "$WAIT_LOG"

cd "$MM"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONUNBUFFERED=1 \
  /root/shock/conda_envs/viva/bin/accelerate launch \
    --num_processes 8 \
    --mixed_precision bf16 \
    train.py \
    --config "$CONFIG" \
    --checkpoint_dir "$EXP_DIR" \
  > "$LOG" 2>&1
echo "$(date '+%F %T')  Training process exited with $?" | tee -a "$WAIT_LOG"
