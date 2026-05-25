"""Generate equal-time milestone JSONLs for aloha-{towel, candy, coffee}, then
write a merged JSONL with disambiguated episode_idx for multi-task SES training.

Per-episode stage structure (uses each episode's OWN frame count):
  - N = 3 stages of equal length
  - 1 critical_window per stage = last 12% of the stage (so the SES formula has a
    meaningful ordinary/critical split)

Offsets:
  - towel  : episode_idx 0..49   (offset 0)
  - candy  : episode_idx 100..149 (offset 100)
  - coffee : episode_idx 200..249 (offset 200)  [from existing JSONL]

Outputs:
  - milestones_aloha_towel_equaltime.jsonl     (just for inspection)
  - milestones_aloha_candy_equaltime.jsonl     (just for inspection)
  - milestones_3task_merged.jsonl              (the file the dataset will load)
"""
import json, glob, os
import pandas as pd

ROOT  = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/sim-TA0509-prep-0520.0850"
COFFEE_SRC = f"{ROOT}/milestones_aloha_coffee_multicrit.jsonl"

TASKS = [
    ("aloha_static_towel",  0,   None,  f"{ROOT}/milestones_aloha_towel_equaltime.jsonl"),
    ("aloha_static_candy",  100, None,  f"{ROOT}/milestones_aloha_candy_equaltime.jsonl"),
    # coffee comes from existing milestones JSONL, offset 200
    ("aloha_static_coffee", 200, COFFEE_SRC, None),
]

N_STAGES = 3
CRIT_PCT = 0.12                 # last 12% of each stage = critical window
STAGE_LABEL = ["stage_1", "stage_2", "stage_3"]


def episode_lengths(dataset_root: str):
    files = sorted(glob.glob(f"{dataset_root}/data/chunk-000/*.parquet"))
    return [len(pd.read_parquet(f, columns=[])) for f in files]


def build_equaltime_milestones(n_frames: int):
    """Returns a list of N_STAGES milestone dicts for a single episode."""
    stage_starts = [int(round(k * n_frames / N_STAGES)) for k in range(N_STAGES)]
    stage_ends   = stage_starts[1:] + [n_frames]
    out = []
    for k in range(N_STAGES):
        s, e = stage_starts[k], stage_ends[k]
        stage_len = max(e - s, 1)
        cw_start = s + int(round(stage_len * (1.0 - CRIT_PCT)))
        cw_end   = e
        if cw_end - cw_start < 2: cw_start = max(s + 1, cw_end - 2)
        crit_frame = cw_start                                # ordinary→critical boundary
        out.append({
            "start_frame": int(s),
            "critical_frame": int(crit_frame),
            "label": STAGE_LABEL[k],
            "critical_windows": [[int(cw_start), int(cw_end)]],
        })
    return out


merged_rows = []
for task, offset, src, out_path in TASKS:
    data_root = f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{task}"
    if src is None:
        # Equal-time generation
        ep_lens = episode_lengths(data_root)
        rows = []
        for ep_local, T in enumerate(ep_lens):
            if T == 0: continue
            milestones = build_equaltime_milestones(T)
            row = {
                "episode_idx": ep_local + offset,
                "n_frames": int(T),
                "num_milestones": len(milestones),
                "milestones": milestones,
            }
            rows.append(row)
        if out_path:
            with open(out_path, "w") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
            print(f"  wrote {len(rows):>3d} equal-time rows → {out_path}")
        merged_rows.extend(rows)
    else:
        # Existing JSONL — apply offset
        rows = [json.loads(l) for l in open(src) if l.strip()]
        for r in rows:
            r = dict(r)
            r["episode_idx"] = int(r["episode_idx"]) + offset
            merged_rows.append(r)
        print(f"  read {len(rows):>3d} rows (offset {offset:>3d}) ← {src}")

merged_path = f"{ROOT}/milestones_3task_merged.jsonl"
with open(merged_path, "w") as f:
    for r in merged_rows: f.write(json.dumps(r) + "\n")
print(f"\n  wrote {len(merged_rows)} merged rows → {merged_path}")
print(f"  episode_idx range: {min(r['episode_idx'] for r in merged_rows)} … {max(r['episode_idx'] for r in merged_rows)}")
