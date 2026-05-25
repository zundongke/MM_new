"""Three-module visualization: ViVa value + SimilarityModule score per frame.

Plot per-frame curves for one episode of the Aloha Coffee dataset:
    module 1 (ViVa)              -> predicted value (V-time / V-sim ramp)
    module 2 (SimilarityModule)  -> sim(milestone_image, future_state)
    module 3 (milestone image)   -> GT milestone image  OR  cosmos-predict2.5 frame

Module 3 lives in a different conda env (cosmos-predict2.5). For v1 we use
the GT milestone image (cam_high at the last frame of the current stage),
which is exactly what the SimilarityModule was trained against. To swap in
Cosmos-predicted milestones, pre-compute them with
    MM-value/tools/run_cosmos_label.py
and point --cosmos-images-dir at the resulting PNG directory.

Usage:
    # fast mode  - skips ViVa, only validates SimilarityModule against GT value
    python visualize_three_modules.py \\
        --sim-ckpt   data/exps/sim-.../checkpoints/sim_step_500.pt \\
        --viva-cfg   config/train_repro_coffee_ms_v4.yaml \\
        --episode    0  --stride 10  \\
        --output-dir data/exps/sim-.../visualizations  \\
        --no-viva

    # full mode  - also runs ViVa (slow but real)
    python visualize_three_modules.py \\
        --sim-ckpt   data/exps/sim-.../checkpoints/sim_step_500.pt \\
        --viva-ckpt  data/exps/viva-AlohaCofMSv4-.../checkpoint_step_4000  \\
        --viva-cfg   config/train_repro_coffee_ms_v4.yaml \\
        --episode    0  --stride 25  \\
        --output-dir data/exps/sim-.../visualizations
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from similarity_model import SimilarityModule
from viva_dataset import VivaDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("viz3")


# ----------------------------------------------------------------------------
# Dataset helpers (mirror inference.py)
# ----------------------------------------------------------------------------

def _build_dataset(viva_cfg: OmegaConf) -> VivaDataset:
    ds = viva_cfg.dataset
    data_paths = list(ds.data_paths) if hasattr(ds, "data_paths") and ds.data_paths else None
    task_configs = None
    if hasattr(ds, "tasks") and ds.tasks is not None:
        task_configs = [OmegaConf.to_container(t, resolve=True) for t in ds.tasks]

    value_design = None
    if hasattr(ds, "value_design") and ds.value_design is not None:
        value_design = OmegaConf.to_container(ds.value_design, resolve=True)

    return VivaDataset(
        data_paths=data_paths,
        video_height=viva_cfg.common.video_height,
        video_width=viva_cfg.common.video_width,
        max_samples=getattr(ds, "max_samples", None),
        future_offset=getattr(ds, "future_offset", 50),
        task_configs=task_configs,
        value_design=value_design,
        milestones_jsonl=getattr(ds, "milestones_jsonl", None),
        num_neg_states=4,
    )


def _episode_indices(dataset: VivaDataset, episode_idx: int) -> Tuple[int, int]:
    """Return (global_start, episode_length) for a given episode_idx."""
    lengths = dataset._subdataset_episode_lengths[0]
    if episode_idx >= len(lengths):
        raise ValueError(f"episode {episode_idx} out of range ({len(lengths)} episodes)")
    start = sum(lengths[:episode_idx])
    return int(start), int(lengths[episode_idx])


def _sample_to_tensors(dataset: VivaDataset, global_idx: int):
    """Load a single frame's (state, cam_high, cam_left, cam_right) tensors."""
    sample = dataset.lerobot_dataset[global_idx]

    # state
    state_raw = sample.get("observation.state", None)
    if state_raw is None:
        state = torch.zeros(14)
    else:
        state = state_raw.float() if isinstance(state_raw, torch.Tensor) \
                else torch.tensor(state_raw, dtype=torch.float32)
        state = torch.clamp(state, dataset.state_min, dataset.state_max)
        state = (state - dataset.state_min) / (dataset.state_max - dataset.state_min + 1e-8)
        state = state * 2 - 1

    # images
    H, W = dataset.video_height, dataset.video_width
    def _img(k):
        raw = sample.get(k, None)
        return dataset._process_image(raw) if raw is not None else torch.zeros(3, H, W)
    return {
        "state": state,
        "cam_high": _img("observation.images.cam_high"),
        "cam_left": _img("observation.images.cam_left_wrist"),
        "cam_right": _img("observation.images.cam_right_wrist"),
        "frame_index": int(sample["frame_index"].item()
                           if isinstance(sample["frame_index"], torch.Tensor)
                           else sample["frame_index"]),
    }


def _stage_for_frame(dataset: VivaDataset, episode_idx: int,
                     frame_idx: int, episode_length: int):
    """Return (stage_idx, stage_start, stage_end, milestone_frame) — or None
    if no milestones for this episode."""
    pairs = dataset._episode_milestones.get(episode_idx)
    if not pairs:
        return None
    stage_idx = 0
    for k in range(len(pairs)):
        if pairs[k][0] <= frame_idx:
            stage_idx = k
    stage_start = pairs[stage_idx][0]
    stage_end = pairs[stage_idx + 1][0] if stage_idx + 1 < len(pairs) else episode_length
    milestone_frame = min(max(stage_end - 1, 0), episode_length - 1)
    return stage_idx, stage_start, stage_end, milestone_frame


# ----------------------------------------------------------------------------
# Module loading
# ----------------------------------------------------------------------------

def _load_similarity_module(ckpt_path: str, device: torch.device) -> SimilarityModule:
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    # Infer embed_dim from the projection layer
    proj_w = state_dict.get("image_encoder.proj.weight")
    embed_dim = int(proj_w.shape[0]) if proj_w is not None else 128
    state_w = state_dict.get("state_encoder.mlp.0.weight")
    state_dim = int(state_w.shape[1]) if state_w is not None else 14
    module = SimilarityModule(embed_dim=embed_dim, state_dim=state_dim)
    module.load_state_dict(state_dict)
    module.to(device).eval()
    logger.info(f"Loaded SimilarityModule from {ckpt_path}  "
                f"(embed_dim={embed_dim}, state_dim={state_dim})")
    return module


def _load_viva(ckpt_dir: str, config_path: str, device: torch.device):
    """Heavy: imports WAN model."""
    from viva_model import VivaModel
    from accelerate import Accelerator

    viva_cfg = OmegaConf.load(config_path)
    model = VivaModel(viva_cfg).to(device)
    accelerator = Accelerator()
    accelerator.prepare(model)
    accelerator.load_state(ckpt_dir)
    model.eval()
    logger.info(f"Loaded ViVa from {ckpt_dir}")
    return model


# ----------------------------------------------------------------------------
# Per-frame inference
# ----------------------------------------------------------------------------

@torch.no_grad()
def _viva_predict(viva, batch, device, dtype=torch.bfloat16, num_steps: int = 1):
    """Run VivaModel.predict_value on a 1-frame batch."""
    state = batch["state"].unsqueeze(0).to(device=device, dtype=dtype)
    cam_h = batch["cam_high"].unsqueeze(0).to(device=device, dtype=dtype)
    cam_l = batch["cam_left"].unsqueeze(0).to(device=device, dtype=dtype)
    cam_r = batch["cam_right"].unsqueeze(0).to(device=device, dtype=dtype)
    t5 = torch.zeros(1, 4, 4096, device=device, dtype=dtype)
    out = viva.predict_value(state, cam_l, cam_r, cam_h, t5,
                             num_inference_steps=num_steps)
    return {
        "value": float(out["value"][0].float().item()),
        "future_state": out["future_state"][0].float().cpu(),
    }


@torch.no_grad()
def _sim_score(sim_module, milestone_image, state_vec, device):
    image = milestone_image.unsqueeze(0).to(device=device, dtype=torch.float32)
    state = state_vec.unsqueeze(0).to(device=device, dtype=torch.float32)
    return float(sim_module.similarity(image, state)[0].item())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-ckpt", required=True,
                    help="Path to similarity-module .pt checkpoint.")
    ap.add_argument("--viva-cfg", required=True,
                    help="Path to a ViVa training config (for data paths / value_design).")
    ap.add_argument("--viva-ckpt", default=None,
                    help="Accelerate checkpoint dir for VivaModel. "
                         "If omitted (or --no-viva), the GT value ramp from the dataset is plotted instead.")
    ap.add_argument("--no-viva", action="store_true",
                    help="Skip ViVa entirely; only run SimilarityModule. Fast.")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--num-viva-steps", type=int, default=1)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--cosmos-images-dir", default=None,
                    help="Optional: directory of pre-computed cosmos-predict milestone PNGs "
                         "named {episode}_{frame}.png. If absent, the GT milestone image is used.")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    viva_cfg = OmegaConf.load(args.viva_cfg)

    logger.info("Building dataset...")
    dataset = _build_dataset(viva_cfg)
    g_start, ep_len = _episode_indices(dataset, args.episode)
    logger.info(f"Episode {args.episode}: g_start={g_start}, length={ep_len}")

    if args.episode not in dataset._episode_milestones:
        raise SystemExit(f"Episode {args.episode} has no milestone labels - cannot visualize.")

    pairs = dataset._episode_milestones[args.episode]
    logger.info(f"Stages (start_frame, critical_frame): {pairs}")

    sim_module = _load_similarity_module(args.sim_ckpt, device)

    viva = None
    if not args.no_viva:
        if not args.viva_ckpt:
            raise SystemExit("--viva-ckpt is required unless --no-viva is set.")
        viva = _load_viva(args.viva_ckpt, args.viva_cfg, device)

    # ----- iterate frames -----
    frames, gt_values, gt_is_critical = [], [], []
    pred_values, sim_pred_fs, sim_gt_fs = [], [], []

    frame_indices = list(range(0, ep_len, args.stride))
    if frame_indices[-1] != ep_len - 1:
        frame_indices.append(ep_len - 1)

    for f in frame_indices:
        sample = _sample_to_tensors(dataset, g_start + f)

        # GT value + is_critical (from dataset's _compute_value)
        gt_v, is_crit = dataset._compute_value(f, ep_len, args.episode)
        gt_values.append(float(gt_v))
        gt_is_critical.append(bool(is_crit))

        # Stage / milestone-frame
        stg = _stage_for_frame(dataset, args.episode, f, ep_len)
        _, _, _, ms_frame = stg

        # Module-3 milestone image: GT cam_high at milestone_frame (or Cosmos)
        ms_image = None
        cosmos_path = (
            Path(args.cosmos_images_dir) /
            f"ep{args.episode:04d}_f{ms_frame:05d}.png"
            if args.cosmos_images_dir else None
        )
        if cosmos_path and cosmos_path.exists():
            from PIL import Image
            arr = np.array(Image.open(cosmos_path).convert("RGB"), dtype=np.float32) / 255.0
            ms_image = torch.from_numpy(arr).permute(2, 0, 1)
            ms_image = torch.nn.functional.interpolate(
                ms_image.unsqueeze(0), size=(dataset.video_height, dataset.video_width),
                mode="bilinear", align_corners=False).squeeze(0)
        else:
            ms_sample = _sample_to_tensors(dataset, g_start + ms_frame)
            ms_image = ms_sample["cam_high"]

        # Module 2: sim(milestone_image, current state) — peaks at milestone frame
        current_state = sample["state"]
        sim_gt_fs.append(_sim_score(sim_module, ms_image, current_state, device))

        # Module 1 (optional): ViVa predict
        if viva is not None:
            v_out = _viva_predict(viva, sample, device, num_steps=args.num_viva_steps)
            pred_values.append(v_out["value"])
            # Module 2 with ViVa-predicted future_state (kept for comparison)
            sim_pred_fs.append(_sim_score(sim_module, ms_image, v_out["future_state"], device))
        else:
            pred_values.append(np.nan)
            sim_pred_fs.append(np.nan)

        frames.append(f)
        logger.info(f"frame={f:4d}  GT_v={gt_v:.3f}  is_crit={is_crit}  "
                    f"sim(GT_fs)={sim_gt_fs[-1]:+.3f}  "
                    + (f"pred_v={pred_values[-1]:.3f}  sim(pred_fs)={sim_pred_fs[-1]:+.3f}"
                       if viva is not None else ""))

    # ----- plot -----
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.set_xlabel("frame index")
    ax1.set_ylabel("value  (module 1)", color="#1f4e90")
    ax1.tick_params(axis="y", labelcolor="#1f4e90")
    ax1.set_ylim(-0.05, 1.10)
    ax1.plot(frames, gt_values, color="#1f4e90", lw=1.6, label="GT value (ramp)")
    if viva is not None:
        ax1.plot(frames, pred_values, color="#1f4e90", lw=1.4, ls="--",
                 marker="o", ms=3, label="ViVa pred value")

    ax2 = ax1.twinx()
    ax2.set_ylabel("similarity  (module 2)", color="#9c2a2a")
    ax2.tick_params(axis="y", labelcolor="#9c2a2a")
    ax2.set_ylim(-1.05, 1.05)
    ax2.plot(frames, sim_gt_fs, color="#9c2a2a", lw=1.6,
             marker="s", ms=3, label="sim(image, current_state)")
    if viva is not None:
        ax2.plot(frames, sim_pred_fs, color="#cf7070", lw=1.4, ls="--",
                 marker="^", ms=3, label="sim(image, ViVa future_state)")

    # stage boundaries (dotted) + critical region (shaded)
    for k, (s, c) in enumerate(pairs):
        ax1.axvline(s, color="#555", ls=":", lw=0.8)
        next_s = pairs[k+1][0] if k+1 < len(pairs) else ep_len
        ax1.axvspan(c, next_s, color="#fce7b4", alpha=0.35,
                    label="critical phase" if k == 0 else None)

    fig.suptitle(
        f"Three-module visualization  -  episode {args.episode}  "
        f"(stride={args.stride}, milestone={'cosmos' if args.cosmos_images_dir else 'GT'})",
        fontsize=12)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()

    png_path = out_dir / f"three_modules_ep{args.episode:04d}.png"
    fig.savefig(png_path, dpi=140)
    plt.close(fig)
    logger.info(f"Wrote {png_path}")

    # also dump per-frame JSON for downstream use
    json_path = out_dir / f"three_modules_ep{args.episode:04d}.json"
    rows = []
    for i, f in enumerate(frames):
        rows.append({
            "frame": int(f),
            "gt_value": float(gt_values[i]),
            "is_critical": bool(gt_is_critical[i]),
            "sim_current_state": float(sim_gt_fs[i]),
            "viva_pred_value": (None if viva is None else float(pred_values[i])),
            "sim_viva_future_state": (None if viva is None else float(sim_pred_fs[i])),
        })
    json_path.write_text(json.dumps({"episode": args.episode, "pairs": pairs,
                                     "frames": rows}, indent=2))
    logger.info(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
