"""Generate per-episode milestone JSONLs where stage boundaries come from each
episode's OWN data (gripper-transition detection), not from equal slicing.

Per-episode rule (uniform across towel / candy / coffee):
  1. Read observation.state from the parquet
  2. Smooth gripper signals (state[6], state[13]) with moving average
  3. Compute |dv/dt| of each smoothed signal
  4. Pick the top-2 most prominent gripper events (combined, deduplicated) → 2 cut frames
  5. Cut frames partition the episode into N=3 stages
  6. Per stage, the last 12% = critical_window (gives SES an ordinary→critical split)

Outputs:
  - milestones_aloha_{towel,candy,coffee}_self.jsonl
  - milestones_3task_merged.jsonl    (concatenated with offsets 0 / 100 / 200)
"""
import json, os, glob
import numpy as np
import pandas as pd

ROOT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/sim-TA0509-prep-0520.0850"
TASKS = [
    ("aloha_static_towel",  0,   f"{ROOT}/milestones_aloha_towel_self.jsonl"),
    ("aloha_static_candy",  100, f"{ROOT}/milestones_aloha_candy_self.jsonl"),
    ("aloha_static_coffee", 200, f"{ROOT}/milestones_aloha_coffee_self.jsonl"),
]

N_STAGES   = 3
SMOOTH_WIN = 10
MIN_GAP    = 60      # min frames between two adjacent cuts
CRIT_PCT   = 0.12    # last 12 % of each stage = critical window
LABELS     = ["stage_1", "stage_2", "stage_3"]


def smooth(x, w):
    if w <= 1: return x
    pad = w // 2
    xp = np.pad(x, pad, mode="edge")
    return np.convolve(xp, np.ones(w) / w, mode="valid")[:len(x)]


def detect_cuts(state: np.ndarray, n_cuts: int = N_STAGES - 1) -> list:
    """Return n_cuts frame indices = peaks of |d gripper / dt|."""
    T = state.shape[0]
    grippers = [state[:, 6], state[:, 13]]
    # combine gripper derivative magnitudes
    accel = np.zeros(T)
    for g in grippers:
        gs = smooth(g, SMOOTH_WIN)
        gd = np.abs(np.gradient(gs))
        # normalize by signal range to balance left/right
        rng = max(gs.max() - gs.min(), 1e-6)
        accel += gd / rng
    # peak picking: walk by descending |d|, accept if MIN_GAP from already-picked
    order = np.argsort(-accel)
    picked = []
    for idx in order:
        if 0.1 * T < idx < 0.9 * T:                # avoid first/last 10 %
            if all(abs(idx - p) >= MIN_GAP for p in picked):
                picked.append(int(idx))
                if len(picked) == n_cuts: break
    picked.sort()
    if len(picked) < n_cuts:                       # pad with even cuts if needed
        for k in range(1, n_cuts + 1):
            cand = int(round(k * T / (n_cuts + 1)))
            if all(abs(cand - p) >= MIN_GAP for p in picked):
                picked.append(cand)
                if len(picked) >= n_cuts: break
        picked.sort()
        picked = picked[:n_cuts]
    return picked


def build_milestones(cut_frames, n_frames):
    stage_starts = [0] + list(cut_frames)
    stage_ends   = list(cut_frames) + [n_frames]
    out = []
    for k in range(N_STAGES):
        s, e = stage_starts[k], stage_ends[k]
        stage_len = max(e - s, 1)
        cw_start = s + int(round(stage_len * (1.0 - CRIT_PCT)))
        cw_end   = e
        if cw_end - cw_start < 2: cw_start = max(s + 1, cw_end - 2)
        out.append({
            "start_frame": int(s),
            "critical_frame": int(cw_start),
            "label": LABELS[k],
            "critical_windows": [[int(cw_start), int(cw_end)]],
        })
    return out


merged = []
for task, offset, out_path in TASKS:
    pq_dir = f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{task}/data/chunk-000"
    files  = sorted(glob.glob(f"{pq_dir}/*.parquet"))
    rows   = []
    for ep_local, f in enumerate(files):
        try:
            df = pd.read_parquet(f)
        except Exception:
            continue
        T = len(df)
        if T == 0: continue
        state = np.stack(df["observation.state"].values).astype(float)
        cuts = detect_cuts(state)
        milestones = build_milestones(cuts, T)
        row = {
            "episode_idx": ep_local + offset,
            "n_frames":   int(T),
            "num_milestones": N_STAGES,
            "milestones": milestones,
        }
        rows.append(row)
    with open(out_path, "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"  wrote {len(rows):>3d} rows  (offset {offset:>3d}, T={rows[0]['n_frames']})  → {out_path}")
    merged.extend(rows)

merged_path = f"{ROOT}/milestones_3task_merged.jsonl"
with open(merged_path, "w") as f:
    for r in merged: f.write(json.dumps(r) + "\n")
print(f"\n  wrote {len(merged)} merged rows → {merged_path}")
print(f"  episode_idx range: {min(r['episode_idx'] for r in merged)} … {max(r['episode_idx'] for r in merged)}")
# Sample: print one episode per task
for task, offset, _ in TASKS:
    for r in merged:
        if offset <= r['episode_idx'] < offset + 5:
            cuts = [m['start_frame'] for m in r['milestones']][1:]
            print(f"  {task:<22s} ep{r['episode_idx']-offset:<3d}  T={r['n_frames']:<5d}  cuts={cuts}")
            break
