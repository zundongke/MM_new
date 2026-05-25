#!/usr/bin/env bash
# Wait for the current TaskA bs=192 queue (V2md + V3fd) to free all 8 GPUs,
# then resume V1ms from step_3241 at bs=16 (per-device 2 × 8 GPUs × accum 1).
# Goal: test if smaller batches can break today's prior-collapse.
set -u

MM=/vePFS-East/comp_robot/zundong/MM/ViVa
CFG=$MM/config/train_viva-TaskA-MC-V1ms-bs16-resume3241.yaml
EXP=$MM/data/exps/viva-TaskA-MC-V1ms-bs16-resume3241-0523
mkdir -p "$EXP"

WAIT_LOG=$EXP/wait.log
TRAIN_LOG=$EXP/train.log
echo "$(date '+%F %T')  waiting for 8 idle GPUs (util<5, free>=50GB) ..." | tee -a "$WAIT_LOG"

check_all_free() {
    local out n_ok=0
    out=$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    while IFS=', ' read -r mfree util; do
        mfree=${mfree// /}; util=${util// /}
        if [[ "$util" -lt 5 && "$mfree" -ge 50000 ]]; then n_ok=$((n_ok+1)); fi
    done <<< "$out"
    [[ "$n_ok" -eq 8 ]]
}

while ! check_all_free; do
    sleep 60
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader >> "$WAIT_LOG"
    echo "  ---- $(date '+%F %T')" >> "$WAIT_LOG"
done

echo "$(date '+%F %T')  GPUs free, launching V1ms bs=16 resume ..." | tee -a "$WAIT_LOG"
cd "$MM"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONUNBUFFERED=1 \
  /root/shock/conda_envs/viva/bin/accelerate launch \
    --num_processes 8 --mixed_precision bf16 \
    train.py --config "$CFG" --checkpoint_dir "$EXP" \
  > "$TRAIN_LOG" 2>&1
echo "$(date '+%F %T')  done (exit $?)" | tee -a "$WAIT_LOG"
