"""
Visualize predicted-vs-true value curves for a few episodes from milestones_val.

For each episode, concatenates its m0..m(N-1) clips into one timeline (frame 0
of m0 → frame 12 of m(N-1)) and plots ŷ_t (model) vs y_t (idea.md staged formula)
across the whole episode. Stage boundaries are marked with vertical dashed lines.
"""

import argparse
import logging
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import load_model
from roboreward_dataset import MilestonesDataset, _MILESTONE_PAT

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--videos_root",
                    default="/vePFS-East/comp_robot/zundong/RoboReward/milestones_val/videos")
    ap.add_argument("--episode_indices", type=int, nargs="+", default=[0, 5, 12, 25],
                    help="indices into the alphabetically-sorted episode list")
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="output PNG path")
    args = ap.parse_args()

    config = OmegaConf.load(args.config)
    H = config.common.video_height
    W = config.common.video_width
    T1 = int(config.dataset.get('ordinary_frames', 9))
    T2 = int(config.dataset.get('critical_frames', 4))

    # Reuse MilestonesDataset just for the frame loader / staged-value helpers.
    ds = MilestonesDataset(
        videos_root=args.videos_root,
        video_height=H, video_width=W,
        ordinary_frames=T1, critical_frames=T2,
        max_episodes=max(args.episode_indices) + 1,
        frame_stride=1,
    )

    selected = []
    for ep_idx in args.episode_indices:
        if ep_idx >= len(ds.episodes):
            logger.warning(f"episode index {ep_idx} out of range "
                           f"({len(ds.episodes)} episodes); skipping")
            continue
        selected.append(ep_idx)
    if not selected:
        raise SystemExit("no valid episodes selected")
    logger.info(f"Selected episodes: {selected}")

    # Build a flat list of (ep, stage, frame_in_clip) for ALL frames of selected episodes.
    plan = []  # one entry per frame
    for ep_idx in selected:
        ep = ds.episodes[ep_idx]
        for s in range(ep['n_stages']):
            for f in range(ep['stage_n_frames'][s]):
                plan.append((ep_idx, s, f))
    logger.info(f"Total frames to infer: {len(plan)}")

    # Decode all frames upfront so inference is a clean loop.
    import decord
    imgs = []
    for ep_idx, s, f in plan:
        path = ds.episodes[ep_idx]['stage_paths'][s]
        vr = decord.VideoReader(path, num_threads=1)
        frame_np = vr[f].asnumpy()
        imgs.append(ds._process_frame(frame_np))

    # Load model + run inference in batches.
    model = load_model(args.checkpoint, config, device=args.device)
    model.eval()

    preds = np.zeros(len(plan), dtype=np.float32)
    import time
    t0 = time.time()
    for b in range(0, len(plan), args.batch_size):
        chunk = imgs[b:b + args.batch_size]
        B = len(chunk)
        cam = torch.stack(chunk).to(args.device, dtype=model.dtype)
        state = torch.zeros(B, 14, device=args.device, dtype=model.dtype)
        t5 = torch.zeros(B, 4, 4096, device=args.device, dtype=model.dtype)
        out = model.predict_value(
            state=state, cam_left_wrist=cam, cam_right_wrist=cam,
            cam_high=cam, t5_embeddings=t5,
            num_inference_steps=args.num_inference_steps,
        )
        ys = out['value'].float().cpu().numpy()
        preds[b:b + B] = ys
        elapsed = time.time() - t0
        logger.info(f"  inferred {b+B}/{len(plan)}  elapsed {elapsed:.1f}s")

    # Compute synthetic GT for every frame.
    gt = np.zeros(len(plan), dtype=np.float32)
    for j, (ep_idx, s, f) in enumerate(plan):
        ep = ds.episodes[ep_idx]
        y, _ = ds._staged_value(s, f, ep['stage_n_frames'][s], ep['n_stages'])
        gt[j] = y

    # Group results by episode for plotting.
    by_ep = defaultdict(list)
    for j, (ep_idx, s, f) in enumerate(plan):
        by_ep[ep_idx].append((s, f, preds[j], gt[j]))

    # Figure: one row per episode.
    n_eps = len(selected)
    fig, axes = plt.subplots(n_eps, 1, figsize=(11, 2.6 * n_eps), squeeze=False)
    for row, ep_idx in enumerate(selected):
        rows = by_ep[ep_idx]
        # rows are already in plan order = stage-major then frame
        x = np.arange(len(rows))
        pred_curve = np.array([r[2] for r in rows])
        gt_curve = np.array([r[3] for r in rows])
        stages = np.array([r[0] for r in rows])
        N = ds.episodes[ep_idx]['n_stages']

        ax = axes[row, 0]
        ax.plot(x, gt_curve, label="staged GT (idea.md)", color="#2a4a76", linewidth=2)
        ax.plot(x, pred_curve, label="model ŷ_t",
                color="#c0392b", linewidth=1.4, marker='o', markersize=3, alpha=0.85)

        # vertical lines at stage boundaries
        boundary = 0
        for s in range(N - 1):
            boundary += ds.episodes[ep_idx]['stage_n_frames'][s]
            ax.axvline(boundary - 0.5, color='gray', linestyle='--', alpha=0.5)

        # shade critical regions (last T2 frames of each clip)
        offset = 0
        for s in range(N):
            clip_n = ds.episodes[ep_idx]['stage_n_frames'][s]
            ord_len = max(1, round(clip_n * T1 / (T1 + T2)))
            ord_len = min(ord_len, clip_n - 1)
            crit_start = offset + ord_len
            crit_end = offset + clip_n
            ax.axvspan(crit_start - 0.5, crit_end - 0.5, color='orange',
                       alpha=0.10, zorder=0)
            offset += clip_n

        ax.set_xlim(-0.5, len(rows) - 0.5)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("frame index across concatenated episode")
        ax.set_ylabel("value")
        base = ds.episodes[ep_idx]['base']
        short = base.split('_originalsplit_')[0][:30] + "..."
        ax.set_title(f"Episode {ep_idx}  ({short}, N={N} stages)  "
                     f"shaded = critical region", fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc='upper left', fontsize=9)

    fig.suptitle(f"ViVa value curves on milestones_val — "
                 f"checkpoint_step_5000, K={args.num_inference_steps} inference steps",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")
    pdf_path = out_path.with_suffix(".pdf")
    fig.savefig(pdf_path)
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
