"""
Periodic value-curve visualization for VivaDataset (LeRobot) checkpoints.

Picks one or more held-out episodes from the training dataset, samples
frames at a fixed stride, and runs predict_value on each. Plots ŷ_t against
the staged GT computed by the same _compute_value used at training time
(so the GT really is what the model was asked to fit, not an ad-hoc curve).

Designed to be called repeatedly by viz_after_train.sh after a run finishes,
once per saved checkpoint, producing value_curves_step<N>.png in the exp dir.
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import load_model
from viva_dataset import VivaDataset

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


def pick_sample_points(dataset, episode_ids, frame_stride=20):
    """
    Walk dataset.lerobot_dataset to find global-index ranges for given
    (sub_ds_idx, episode_index) pairs, then subsample frames at stride.
    Returns list of (global_idx, episode_idx, frame_in_episode, ep_length).
    """
    points = []
    cum = dataset.lerobot_dataset.cumulative_sizes
    for ep_idx in episode_ids:
        # episode_ids assumed to be global episode indices into the first sub-dataset
        sub_ds_idx = 0
        ep_lens = dataset._subdataset_episode_lengths[sub_ds_idx]
        if ep_idx >= len(ep_lens):
            logger.warning(f"episode {ep_idx} out of range (max {len(ep_lens)-1})")
            continue
        ep_len = ep_lens[ep_idx]
        # Find global offset = sum of episode lengths in sub-ds 0 before this episode
        global_start = sum(ep_lens[:ep_idx])
        for f in range(0, ep_len, frame_stride):
            points.append((global_start + f, ep_idx, f, ep_len))
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--episode_ids", type=int, nargs="+", default=[0, 10, 25],
                    help="LeRobot episode indices in the first sub-dataset")
    ap.add_argument("--frame_stride", type=int, default=20,
                    help="Subsample every N frames within each episode")
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True, help="output PNG path")
    ap.add_argument("--also_pdf", action="store_true")
    args = ap.parse_args()

    config = OmegaConf.load(args.config)

    # Build dataset (no state-stats recompute needed for viz; load minimal).
    value_design = None
    if hasattr(config.dataset, "value_design"):
        vd = config.dataset.value_design
        value_design = {
            "num_stages": int(vd.get("num_stages", 1)),
            "ordinary_steps": int(vd.get("ordinary_steps", 1)),
            "critical_steps": int(vd.get("critical_steps", 1)),
            "v_stage": float(vd.get("v_stage", 1.0)),
        }
    ds = VivaDataset(
        data_paths=list(config.dataset.data_paths),
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        future_offset=int(getattr(config.dataset, "future_offset", 50)),
        value_design=value_design,
    )
    logger.info(f"Dataset built: {len(ds)} frames, episodes={len(ds._subdataset_episode_lengths[0])}")

    points = pick_sample_points(ds, args.episode_ids, args.frame_stride)
    logger.info(f"Sampling {len(points)} frames across {len(args.episode_ids)} episodes")

    # Load t5 embedding for cross-attn
    t5_path = getattr(config.dataset, "t5_embedding_path", None)
    if t5_path and os.path.exists(t5_path):
        t5_emb_single = torch.load(t5_path, map_location="cpu", weights_only=False)
        logger.info(f"Loaded t5: {t5_emb_single.shape}")
    else:
        t5_emb_single = torch.zeros(4, 4096)
        logger.warning("No t5 embedding found, using zeros")

    model = load_model(args.checkpoint, config, device=args.device)
    model.eval()
    t5_emb_single = t5_emb_single.to(args.device, dtype=model.dtype)

    preds = np.zeros(len(points), dtype=np.float32)
    gts = np.zeros(len(points), dtype=np.float32)
    is_crits = np.zeros(len(points), dtype=bool)

    t0 = time.time()
    cursor = 0
    while cursor < len(points):
        chunk_pts = points[cursor:cursor + args.batch_size]
        # Pull samples from VivaDataset by global idx; track local→global slot.
        usable_samples = []
        usable_local_idx = []  # offset within this chunk
        for local_i, (g, ep, f, ep_len) in enumerate(chunk_pts):
            try:
                usable_samples.append(ds[g])
                usable_local_idx.append(local_i)
            except Exception as e:
                logger.warning(f"sample {g} (ep {ep} fr {f}) failed: {e}")
        if not usable_samples:
            cursor += len(chunk_pts)
            continue
        B = len(usable_samples)
        cam_high = torch.stack([s["cam_high"] for s in usable_samples]).to(args.device, dtype=model.dtype)
        cam_left = torch.stack([s["cam_left_wrist"] for s in usable_samples]).to(args.device, dtype=model.dtype)
        cam_right = torch.stack([s["cam_right_wrist"] for s in usable_samples]).to(args.device, dtype=model.dtype)
        state = torch.stack([s["state"] for s in usable_samples]).to(args.device, dtype=model.dtype)
        t5 = t5_emb_single.unsqueeze(0).expand(B, -1, -1)

        out = model.predict_value(
            state=state, cam_left_wrist=cam_left, cam_right_wrist=cam_right,
            cam_high=cam_high, t5_embeddings=t5,
            num_inference_steps=args.num_inference_steps,
        )
        ys = out["value"].float().cpu().numpy()
        for j, s in enumerate(usable_samples):
            idx_in_global = cursor + usable_local_idx[j]
            preds[idx_in_global] = float(ys[j])
            gts[idx_in_global] = float(s["value"])
            is_crits[idx_in_global] = bool(s["is_critical"])
        cursor += len(chunk_pts)
        elapsed = time.time() - t0
        if cursor % (args.batch_size * 5) == 0 or cursor >= len(points):
            logger.info(f"  inferred {cursor}/{len(points)}  elapsed {elapsed:.1f}s")

    # Plot — one row per episode
    n_eps = len(args.episode_ids)
    fig, axes = plt.subplots(n_eps, 1, figsize=(11, 2.4 * n_eps), squeeze=False)

    # Compute is_critical region for shading (per episode)
    by_ep = {ep: [] for ep in args.episode_ids}
    for k, (g, ep, f, ep_len) in enumerate(points):
        by_ep[ep].append((f, ep_len, preds[k], gts[k], is_crits[k]))

    for row, ep in enumerate(args.episode_ids):
        rows = by_ep[ep]
        if not rows:
            continue
        rows.sort(key=lambda r: r[0])
        x = np.array([r[0] for r in rows])
        ep_len = rows[0][1]
        pred_curve = np.array([r[2] for r in rows])
        gt_curve = np.array([r[3] for r in rows])
        crit_mask = np.array([r[4] for r in rows])

        ax = axes[row, 0]
        ax.plot(x, gt_curve, label="staged GT (idea.md)", color="#2a4a76", linewidth=2)
        ax.plot(x, pred_curve, label="model ŷ_t",
                color="#c0392b", linewidth=1.4, marker='o', markersize=3, alpha=0.85)
        # Shade critical (synthetic) region
        if crit_mask.any():
            critical_xs = x[crit_mask]
            for cx in critical_xs:
                ax.axvspan(cx - args.frame_stride / 2, cx + args.frame_stride / 2,
                           color='orange', alpha=0.10, zorder=0)

        ax.set_xlim(0, ep_len)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("frame index")
        ax.set_ylabel("value")
        ax.set_title(f"ALOHA coffee episode {ep}  (length={ep_len})  "
                     f"shaded = synthetic critical region", fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc='upper left', fontsize=9)

    ckpt_name = os.path.basename(args.checkpoint.rstrip("/"))
    fig.suptitle(f"ViVa value curves — {ckpt_name}, K={args.num_inference_steps}",
                 fontsize=12, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    print(f"Wrote {out_path}")
    if args.also_pdf:
        pdf_path = out_path.with_suffix(".pdf")
        fig.savefig(pdf_path)
        print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
