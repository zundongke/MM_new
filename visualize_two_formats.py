"""
Plot the two supervision-target shapes side-by-side on the same ALOHA episodes:
  • original ViVa:  y_t = (L − 1 − t) / (L − 1)   — linear value-to-go, 1 → 0
  • idea.md staged: y_t = staged V-time / V-sim    — increasing staircase, 0 → ~0.85
No inference needed — this is pure target curve comparison.
"""

import argparse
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
    ap.add_argument("--episode_ids", type=int, nargs="+", default=[0, 10, 25])
    ap.add_argument("--frame_stride", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    config = OmegaConf.load(args.config)

    value_design = None
    if hasattr(config.dataset, "value_design"):
        vd = config.dataset.value_design
        value_design = {
            "num_stages": int(vd.get("num_stages", 1)),
            "ordinary_steps": int(vd.get("ordinary_steps", 1)),
            "critical_steps": int(vd.get("critical_steps", 1)),
            "v_stage": float(vd.get("v_stage", 1.0)),
        }
    # Build dataset; we only need _compute_value + episode lengths, not the video frames.
    ds = VivaDataset(
        data_paths=list(config.dataset.data_paths),
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        future_offset=int(getattr(config.dataset, "future_offset", 50)),
        value_design=value_design,
        skip_video_decoding=True,
    )

    ep_lens = ds._subdataset_episode_lengths[0]

    n_eps = len(args.episode_ids)
    fig, axes = plt.subplots(n_eps, 1, figsize=(11, 2.6 * n_eps), squeeze=False)

    for row, ep_idx in enumerate(args.episode_ids):
        if ep_idx >= len(ep_lens):
            continue
        ep_len = ep_lens[ep_idx]
        frames = np.arange(0, ep_len, args.frame_stride)

        # idea.md staged (current training target)
        staged = np.array([
            ds._compute_value(int(f), int(ep_len))[0] for f in frames
        ])
        # original ViVa value-to-go: linear decreasing 1 → 0
        denom = max(ep_len - 1, 1)
        original = (denom - frames) / denom

        ax = axes[row, 0]
        ax.plot(frames, original, label="original ViVa  (y = 1 − t/(L−1))",
                color="#2e7d32", linewidth=2, linestyle='--')
        ax.plot(frames, staged, label="idea.md staged  (V-time / V-sim, N=3)",
                color="#2a4a76", linewidth=2)

        # Shade synthetic critical regions (last T2/(T1+T2) of each stage)
        if value_design is not None:
            N = value_design["num_stages"]
            T1, T2 = value_design["ordinary_steps"], value_design["critical_steps"]
            period = T1 + T2
            for i in range(N):
                # critical region in virtual coords: [i*period + T1, (i+1)*period)
                p0_frame = (i * period + T1) * (ep_len - 1) / (N * period)
                p1_frame = (i + 1) * period * (ep_len - 1) / (N * period)
                ax.axvspan(p0_frame, p1_frame, color='orange', alpha=0.10, zorder=0)
            # vertical lines at stage boundaries
            for i in range(1, N):
                boundary_frame = i * period * (ep_len - 1) / (N * period)
                ax.axvline(boundary_frame, color='gray', linestyle='--', alpha=0.5)

        ax.set_xlim(0, ep_len - 1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("frame index")
        ax.set_ylabel("value target")
        ax.set_title(f"ALOHA coffee episode {ep_idx}  (length={ep_len})  "
                     f"shaded = synthetic critical", fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc='center right', fontsize=9)

    fig.suptitle("Supervision-target comparison: original ViVa (decreasing) "
                 "vs idea.md staged (increasing staircase)",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")
    fig.savefig(out_path.with_suffix(".pdf"))
    print(f"Wrote {out_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
