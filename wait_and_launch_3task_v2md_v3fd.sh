#!/usr/bin/env bash
# Wait for 8 idle GPUs (after the V1ms bs=16 resume finishes), then sequentially
# train V2md and V3fd on the 3-task aloha dataset (towel + candy + coffee).
# V1ms is NOT in this queue — it was already trained as
#   data/exps/viva-AlohaCofSES-3task-bs192-1ep-0522/
# (same config family, only future_state_rule="milestone_fixed").
set -u

MM=/vePFS-East/comp_robot/zundong/MM/ViVa

check_all_free() {
    local out n_ok=0
    out=$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    while IFS=', ' read -r mfree util; do
        mfree=${mfree// /}; util=${util// /}
        if [[ "$util" -lt 5 && "$mfree" -ge 50000 ]]; then n_ok=$((n_ok+1)); fi
    done <<< "$out"
    [[ "$n_ok" -eq 8 ]]
}

WAIT_LOG=$MM/data/exps/wait_3task_v2md_v3fd.log
mkdir -p $MM/data/exps
echo "$(date '+%F %T')  Waiting for 8 idle GPUs..." | tee -a $WAIT_LOG

while ! check_all_free; do
    sleep 60
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader >> $WAIT_LOG
    echo "  ---- $(date '+%F %T')" >> $WAIT_LOG
done

echo "$(date '+%F %T')  GPUs free, launching V2md ..." | tee -a $WAIT_LOG

for v in V2md V3fd; do
    CFG=$MM/config/train_viva-AlohaCofMC-3task-$v-bs192-1ep.yaml
    EXP=$MM/data/exps/viva-AlohaCofMC-3task-$v-bs192-1ep-0524
    mkdir -p $EXP
    echo "$(date '+%F %T')  starting $v ..." | tee -a $WAIT_LOG
    cd $MM
    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONUNBUFFERED=1 \
      /root/shock/conda_envs/viva/bin/accelerate launch \
        --num_processes 8 --mixed_precision bf16 \
        train.py --config $CFG --checkpoint_dir $EXP \
      > $EXP/train.log 2>&1
    echo "$(date '+%F %T')  $v done (exit $?)" | tee -a $WAIT_LOG
done

echo "$(date '+%F %T')  3-task V2md + V3fd done." | tee -a $WAIT_LOG
