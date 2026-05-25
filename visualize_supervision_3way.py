"""
Compare three supervision-target shapes on the same ALOHA episodes:
  • original ViVa  : y = 1 − t/(L−1)              (linear decreasing)
  • synthetic staged: y from idea.md formula with synthetic N=3 from frame_idx
  • real-milestone : y from idea.md formula with per-episode boundaries from Qwen-VL JSONL
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viva_dataset import VivaDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--milestones_jsonl", required=True)
    ap.add_argument("--episode_ids", type=int, nargs="+", default=[0, 10, 25])
    ap.add_argument("--frame_stride", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = OmegaConf.load(args.config)
    vd = config.dataset.value_design
    value_design = {
        "num_stages": int(vd.get("num_stages", 1)),
        "ordinary_steps": int(vd.get("ordinary_steps", 1)),
        "critical_steps": int(vd.get("critical_steps", 1)),
        "v_stage": float(vd.get("v_stage", 1.0)),
    }

    # Synthetic-stage dataset (no milestones JSONL → falls into mode 2)
    ds_syn = VivaDataset(
        data_paths=list(config.dataset.data_paths),
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        future_offset=int(config.dataset.future_offset),
        value_design=value_design,
        skip_video_decoding=True,
    )
    # Real-milestone dataset
    ds_ms = VivaDataset(
        data_paths=list(config.dataset.data_paths),
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        future_offset=int(config.dataset.future_offset),
        value_design=value_design,
        milestones_jsonl=args.milestones_jsonl,
        skip_video_decoding=True,
    )
    ep_lens = ds_syn._subdataset_episode_lengths[0]

    # Load milestone JSONL into a dict for boundary plotting
    ms_by_ep = {}
    for line in open(args.milestones_jsonl):
        row = json.loads(line)
        ms_by_ep[int(row["episode_idx"])] = row

    n_eps = len(args.episode_ids)
    fig, axes = plt.subplots(n_eps, 1, figsize=(12, 3.2 * n_eps), squeeze=False)
    for row_i, ep in enumerate(args.episode_ids):
        if ep >= len(ep_lens):
            continue
        L = ep_lens[ep]
        frames = np.arange(0, L, args.frame_stride)

        y_orig = (L - 1 - frames) / max(L - 1, 1)
        y_syn = np.array([ds_syn._compute_value(int(f), int(L), int(ep))[0] for f in frames])
        y_ms = np.array([ds_ms._compute_value(int(f), int(L), int(ep))[0] for f in frames])

        ax = axes[row_i, 0]
        ax.plot(frames, y_orig, label="original ViVa  (1 → 0)",
                color="#2e7d32", linestyle='--', linewidth=1.6)
        ax.plot(frames, y_syn, label="synthetic staged  (N=3 from frame_idx)",
                color="#888", linewidth=1.6)
        ax.plot(frames, y_ms, label="real-milestone staged  (Qwen-VL)",
                color="#c0392b", linewidth=2.2)

        # Mark real-milestone boundaries with vertical lines + labels
        if ep in ms_by_ep:
            ms = ms_by_ep[ep]["milestones"]
            for j, m in enumerate(ms):
                if j == 0:  # skip frame 0 boundary
                    continue
                ax.axvline(m["start_frame"], color='#c0392b', linestyle=':', alpha=0.5)
                ax.text(m["start_frame"], 0.95, f"m{j}", color='#c0392b',
                        fontsize=8, ha='center')

        ax.set_xlim(0, L - 1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("frame index")
        ax.set_ylabel("value target")
        ax.set_title(f"ALOHA coffee episode {ep}  (L={L}, "
                     f"N_real={ms_by_ep.get(ep, {}).get('num_milestones', '?')} stages)",
                     fontsize=10)
        ax.grid(True, alpha=0.3)
        if row_i == 0:
            ax.legend(loc='center right', fontsize=8.5)

    fig.suptitle("Supervision targets — original linear vs synthetic-staged vs real-milestone",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Wrote {out}")
    print(f"Wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
