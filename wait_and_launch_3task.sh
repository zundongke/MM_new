#!/usr/bin/env bash
# Wait until 8 GPUs each have util<5% AND mem.free>=50 GB, then launch the
# 3-task SES bs=192 1-epoch training.

set -u

MM=/vePFS-East/comp_robot/zundong/MM/ViVa
CONFIG=$MM/config/train_viva-AlohaCofSES-3task-bs192-1ep.yaml
EXP_DIR=$MM/data/exps/viva-AlohaCofSES-3task-bs192-1ep-0522
LOG=$EXP_DIR/train.log
WAIT_LOG=$EXP_DIR/wait.log
SMOKE_OK=$EXP_DIR/.smoke_ok
SMOKE_CFG=$MM/config/train_viva-AlohaCofSES-3task-SMOKE.yaml
SMOKE_DIR=$MM/data/exps/viva-AlohaCofSES-3task-SMOKE
mkdir -p "$EXP_DIR"
mkdir -p "$SMOKE_DIR"

check_all_free() {
    # Return 0 if every GPU has util<5 AND mem.free>=50000 MiB
    local out n_ok=0
    out=$(nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)
    while IFS=', ' read -r mfree util; do
        mfree=${mfree// /}; util=${util// /}
        if [[ "$util" -lt 5 && "$mfree" -ge 50000 ]]; then
            n_ok=$((n_ok + 1))
        fi
    done <<< "$out"
    [[ "$n_ok" -eq 8 ]]
}

run_smoke() {
    find "$SMOKE_DIR" -mindepth 1 -delete 2>/dev/null || true
    CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
      /root/shock/conda_envs/viva/bin/accelerate launch \
        --num_processes 1 --mixed_precision bf16 \
        $MM/train.py \
        --config "$SMOKE_CFG" \
        --checkpoint_dir "$SMOKE_DIR" > "$SMOKE_DIR/train.log" 2>&1
    return $?
}

echo "$(date '+%F %T')  Waiting for 8 GPUs (util<5, free>=50GB)…" | tee -a "$WAIT_LOG"
while ! check_all_free; do
    sleep 60
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader >> "$WAIT_LOG"
    echo "  ---- $(date '+%F %T')" >> "$WAIT_LOG"
done
echo "$(date '+%F %T')  All 8 GPUs free." | tee -a "$WAIT_LOG"

# Run smoke once if not already passed
if [[ ! -f "$SMOKE_OK" ]]; then
    echo "$(date '+%F %T')  Running smoke …" | tee -a "$WAIT_LOG"
    if run_smoke; then
        echo "$(date '+%F %T')  Smoke OK." | tee -a "$WAIT_LOG"
        touch "$SMOKE_OK"
    else
        echo "$(date '+%F %T')  Smoke FAILED.  Aborting." | tee -a "$WAIT_LOG"
        exit 1
    fi
fi

echo "$(date '+%F %T')  Launching full 8-GPU training…" | tee -a "$WAIT_LOG"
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
