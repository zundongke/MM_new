"""
Side-by-side comparison of two ViVa models trained with different supervision
formats, on the same ALOHA coffee episodes:

  • Model A — trained on ORIGINAL ViVa supervision (linear value-to-go, 1 → 0)
  • Model B — trained on IDEA.MD staged supervision (V-time / V-sim, 0 → ~0.85)

For each frame in the chosen episodes, we run predict_value on both models
and plot ŷ_A and ŷ_B against both targets in one panel per episode.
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
from viva_model import VivaModel


def _load_model_sharded(ckpt_dir, config, device):
    """Variant of inference.load_model that also handles sharded safetensors
    (e.g. produced by DeepSpeed zero_to_fp32 conversion).

    Searches in this order:
      1. <ckpt>/model.safetensors                    (single safetensors)
      2. <ckpt>/pytorch_model.bin                    (single bin)
      3. <ckpt>/pytorch_model_fp32.bin/*.safetensors (sharded, from zero_to_fp32)
      4. <ckpt>/*.safetensors                        (sharded directly under ckpt)
    """
    from safetensors.torch import load_file

    model = VivaModel(config)

    # Try single-file first
    for name in ["model.safetensors", "pytorch_model.bin"]:
        p = os.path.join(ckpt_dir, name)
        if os.path.exists(p):
            sd = load_file(p) if p.endswith(".safetensors") else torch.load(p, map_location="cpu", weights_only=False)
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            model = model.to(device).eval()
            logger.info(f"  loaded single-file {p}")
            return model

    # Try sharded directories
    for sub in ["pytorch_model_fp32.bin", ""]:
        dir_path = os.path.join(ckpt_dir, sub) if sub else ckpt_dir
        if not os.path.isdir(dir_path):
            continue
        shards = sorted([f for f in os.listdir(dir_path)
                         if f.endswith(".safetensors") and "model-" in f])
        if not shards:
            continue
        merged = {}
        for s in shards:
            merged.update(load_file(os.path.join(dir_path, s)))
        merged = {k.replace("module.", ""): v for k, v in merged.items()}
        model.load_state_dict(merged, strict=False)
        model = model.to(device).eval()
        logger.info(f"  loaded {len(shards)}-shard ckpt from {dir_path}")
        return model

    raise FileNotFoundError(f"No model weights found in {ckpt_dir}")

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


def run_inference(ckpt, config_path, ds, points, t5_path, args):
    """Load model from ckpt, run predict_value on each point, return preds array."""
    config = OmegaConf.load(config_path)
    if t5_path and os.path.exists(t5_path):
        t5 = torch.load(t5_path, map_location="cpu", weights_only=False)
        logger.info(f"  t5: {t5.shape} from {t5_path}")
    else:
        t5 = torch.zeros(4, 4096)
        logger.warning(f"  no t5 at {t5_path}, using zeros")
    model = _load_model_sharded(ckpt, config, device=args.device)
    t5 = t5.to(args.device, dtype=model.dtype)

    preds = np.zeros(len(points), dtype=np.float32)
    t0 = time.time()
    cursor = 0
    while cursor < len(points):
        chunk_pts = points[cursor:cursor + args.batch_size]
        usable, idx_local = [], []
        for li, (g, _, _, _) in enumerate(chunk_pts):
            try:
                usable.append(ds[g])
                idx_local.append(li)
            except Exception as e:
                logger.warning(f"  sample {g} failed: {e}")
        if not usable:
            cursor += len(chunk_pts)
            continue
        B = len(usable)
        cam_high = torch.stack([s["cam_high"] for s in usable]).to(args.device, dtype=model.dtype)
        cam_left = torch.stack([s["cam_left_wrist"] for s in usable]).to(args.device, dtype=model.dtype)
        cam_right = torch.stack([s["cam_right_wrist"] for s in usable]).to(args.device, dtype=model.dtype)
        state = torch.stack([s["state"] for s in usable]).to(args.device, dtype=model.dtype)
        t5_b = t5.unsqueeze(0).expand(B, -1, -1)
        out = model.predict_value(
            state=state, cam_left_wrist=cam_left, cam_right_wrist=cam_right,
            cam_high=cam_high, t5_embeddings=t5_b,
            num_inference_steps=args.num_inference_steps,
        )
        ys = out["value"].float().cpu().numpy()
        for j, s in enumerate(usable):
            preds[cursor + idx_local[j]] = float(ys[j])
        cursor += len(chunk_pts)
        elapsed = time.time() - t0
        if cursor % (args.batch_size * 5) == 0 or cursor >= len(points):
            logger.info(f"  inferred {cursor}/{len(points)}  elapsed {elapsed:.1f}s")
    # Free GPU
    del model
    torch.cuda.empty_cache()
    return preds


def pick_sample_points(dataset, episode_ids, frame_stride):
    points = []
    ep_lens = dataset._subdataset_episode_lengths[0]
    for ep_idx in episode_ids:
        if ep_idx >= len(ep_lens):
            continue
        ep_len = ep_lens[ep_idx]
        global_start = sum(ep_lens[:ep_idx])
        for f in range(0, ep_len, frame_stride):
            points.append((global_start + f, ep_idx, f, ep_len))
    return points


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_orig", required=True,
                    help="Checkpoint trained with ORIGINAL linear supervision")
    ap.add_argument("--config_orig", required=True,
                    help="Config used for the original-supervision run")
    ap.add_argument("--ckpt_staged", required=True,
                    help="Checkpoint trained with idea.md staged supervision")
    ap.add_argument("--config_staged", required=True,
                    help="Config used for our staged run")
    ap.add_argument("--t5_path",
                    default="/vePFS-East/comp_robot/zundong/ViVa_old/t5_coffee.pt",
                    help="T5 embedding for the coffee task (used for both models)")
    ap.add_argument("--episode_ids", type=int, nargs="+", default=[0, 10, 25])
    ap.add_argument("--frame_stride", type=int, default=30)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Use the staged config to build the dataset (so we get staged GT injected).
    cfg_staged = OmegaConf.load(args.config_staged)
    value_design = {
        "num_stages": int(cfg_staged.dataset.value_design.get("num_stages", 1)),
        "ordinary_steps": int(cfg_staged.dataset.value_design.get("ordinary_steps", 1)),
        "critical_steps": int(cfg_staged.dataset.value_design.get("critical_steps", 1)),
        "v_stage": float(cfg_staged.dataset.value_design.get("v_stage", 1.0)),
    }
    ds = VivaDataset(
        data_paths=list(cfg_staged.dataset.data_paths),
        video_height=cfg_staged.common.video_height,
        video_width=cfg_staged.common.video_width,
        future_offset=int(getattr(cfg_staged.dataset, "future_offset", 50)),
        value_design=value_design,
    )
    logger.info(f"Dataset: {len(ds)} frames")

    points = pick_sample_points(ds, args.episode_ids, args.frame_stride)
    logger.info(f"Sampling {len(points)} frames")

    # Compute both GTs (no inference needed).
    gt_orig = np.zeros(len(points), dtype=np.float32)
    gt_staged = np.zeros(len(points), dtype=np.float32)
    for k, (g, ep, f, ep_len) in enumerate(points):
        gt_orig[k] = (ep_len - 1 - f) / max(ep_len - 1, 1)
        gt_staged[k], _ = ds._compute_value(int(f), int(ep_len))

    # Inference with model A (original supervision)
    logger.info("=" * 60)
    logger.info(f"Model A (ORIGINAL linear): {args.ckpt_orig}")
    pred_orig = run_inference(args.ckpt_orig, args.config_orig, ds, points,
                              args.t5_path, args)
    # Inference with model B (idea.md staged)
    logger.info("=" * 60)
    logger.info(f"Model B (IDEA.MD staged): {args.ckpt_staged}")
    pred_staged = run_inference(args.ckpt_staged, args.config_staged, ds, points,
                                args.t5_path, args)

    # Plot
    n_eps = len(args.episode_ids)
    fig, axes = plt.subplots(n_eps, 1, figsize=(12, 3.0 * n_eps), squeeze=False)
    for row, ep in enumerate(args.episode_ids):
        mask = np.array([p[1] == ep for p in points])
        frames = np.array([p[2] for p in points])[mask]
        order = np.argsort(frames)
        x = frames[order]
        ep_len = points[np.where(mask)[0][0]][3]

        ax = axes[row, 0]
        # ground truth
        ax.plot(x, gt_orig[mask][order], color="#2e7d32", linewidth=2,
                linestyle='--', label="GT (original linear)")
        ax.plot(x, gt_staged[mask][order], color="#2a4a76", linewidth=2,
                label="GT (idea.md staged)")
        # model outputs
        ax.plot(x, pred_orig[mask][order], color="#66bb6a", linewidth=1.4,
                marker='s', markersize=3, alpha=0.9,
                label="ŷ — model A (trained on original)")
        ax.plot(x, pred_staged[mask][order], color="#c0392b", linewidth=1.4,
                marker='o', markersize=3, alpha=0.9,
                label="ŷ — model B (trained on staged)")

        ax.set_xlim(0, ep_len - 1)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("frame index")
        ax.set_ylabel("value")
        ax.set_title(f"ALOHA coffee episode {ep}  (length={ep_len})", fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.legend(loc='center right', fontsize=8.5)
    fig.suptitle("Two supervision formats — predictions vs ground truth "
                 f"(both ckpts at step 4000, K={args.num_inference_steps})",
                 fontsize=12, y=0.998)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Wrote {out}")
    print(f"Wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
