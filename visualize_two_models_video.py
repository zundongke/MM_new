"""
Side-by-side VIDEO comparison of two ViVa models on the same ALOHA-coffee episode:

  • Ours   — MM/ViVa, idea.md staged supervision  (value in [0,1] direct)
  • Theirs — ViVa repo, original linear supervision (value in [-1,1] →(v+1)/2)

The two repos share viva_model.py except for the final value de-normalization
line in `predict_value`. We monkey-patch theirs to apply the legacy (v+1)/2.

Output: MP4 — cam_high on top, live value curve on bottom (ŷ_ours, ŷ_theirs,
GT_linear, GT_staged), plus a side .npz with the cached predictions.
"""

import argparse
import ast
import logging
import os
import sys
import time
from pathlib import Path
from types import MethodType
from typing import Dict, List, Optional

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from viva_dataset import VivaDataset, compute_dataset_state_stats
import viva_model as _vm
from viva_model import VivaModel

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


# ───────────────────────── model loader (sharded-aware) ─────────────────────

def _load_model_sharded(ckpt_dir, config, device):
    """Same loader as visualize_two_models.py — handles single-file or sharded safetensors."""
    from safetensors.torch import load_file

    model = VivaModel(config)

    for name in ["model.safetensors", "pytorch_model.bin"]:
        p = os.path.join(ckpt_dir, name)
        if os.path.exists(p):
            sd = load_file(p) if p.endswith(".safetensors") else torch.load(p, map_location="cpu", weights_only=False)
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=False)
            return model.to(device).eval()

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
        logger.info(f"  loaded {len(shards)}-shard ckpt from {dir_path}")
        return model.to(device).eval()

    raise FileNotFoundError(f"No model weights found in {ckpt_dir}")


# ───────────────── legacy (v+1)/2 predict_value for theirs ──────────────────

def _predict_value_legacy(self, state, cam_left_wrist, cam_right_wrist, cam_high,
                          t5_embeddings, num_inference_steps=50):
    """Mirror of MM/ViVa VivaModel.predict_value, but value = clamp((v+1)/2, 0, 1)
    to match the ViVa repo's original [-1,1] training target."""
    B = state.shape[0]
    device = state.device
    dummy_value = torch.zeros(B, device=device)
    dummy_state = torch.zeros_like(state)

    clean_latent = self.build_latent_sequence(
        state, cam_left_wrist, cam_right_wrist, cam_high, dummy_state, dummy_value)
    condition_mask = _vm.get_condition_mask(B, device=device, dtype=self.dtype)

    latent = clean_latent.clone()
    for idx in _vm.TARGET_INDICES:
        latent[:, :, idx:idx + 1] = torch.randn_like(latent[:, :, idx:idx + 1])

    self.fm_scheduler.set_timesteps(num_inference_steps)
    for i, t in enumerate(self.fm_scheduler.timesteps):
        ts = torch.full((B,), t, device=device, dtype=self.dtype)
        pred = self.forward_denoise(latent, ts, t5_embeddings, condition_mask, clean_latent)
        for idx in _vm.TARGET_INDICES:
            latent[:, :, idx] = self.fm_scheduler.step(pred[:, :, idx], t, latent[:, :, idx])

    value_norm = _vm.extract_value_from_latent(latent)
    value = torch.clamp((value_norm + 1) / 2, 0, 1)  # ← legacy rescaling
    predicted_future_state = _vm.extract_state_from_latent(
        latent, state_dim=14, state_index=_vm.FUTURE_STATE_IDX)
    return {"value": value, "future_state": predicted_future_state}


# ───────────────────────── state-stats helper (txt) ────────────────────────

def load_milestones_with_labels(jsonl_path, episode_idx):
    """Return list of (start_frame, critical_frame, label) for `episode_idx`,
    or None if the file/episode is missing. The dataset's parser drops labels,
    so we re-read here."""
    import json
    if not jsonl_path or not os.path.exists(jsonl_path):
        return None
    with open(jsonl_path) as f:
        for line in f:
            row = json.loads(line)
            if int(row.get("episode_idx", -1)) != int(episode_idx):
                continue
            out = []
            for m in row.get("milestones", []):
                if "start_frame" in m and "critical_frame" in m:
                    s, c = int(m["start_frame"]), int(m["critical_frame"])
                elif "start_frame" in m:
                    s = int(m["start_frame"]); c = s
                else:
                    continue
                lbl = str(m.get("label", "")) or f"stage"
                out.append((s, c, lbl))
            return out
    return None


def load_state_txt(path: str):
    state_min = state_max = None
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("state_min ="):
                state_min = ast.literal_eval(line.split("=", 1)[1].strip())
            elif line.startswith("state_max ="):
                state_max = ast.literal_eval(line.split("=", 1)[1].strip())
    if state_min is None or state_max is None:
        raise ValueError(f"could not parse state_min/state_max from {path}")
    return {"state_min": state_min, "state_max": state_max}


# ───────────────────────── inference over an episode ───────────────────────

@torch.no_grad()
def run_predict(model, ds, global_idxs, t5, device, num_inference_steps, batch_size):
    preds = np.zeros(len(global_idxs), dtype=np.float32)
    cursor = 0
    t0 = time.time()
    while cursor < len(global_idxs):
        chunk = global_idxs[cursor:cursor + batch_size]
        usable, idx_local = [], []
        for li, g in enumerate(chunk):
            try:
                usable.append(ds[g])
                idx_local.append(li)
            except Exception as e:
                logger.warning(f"  sample {g} failed: {e}")
        if not usable:
            cursor += len(chunk)
            continue
        B = len(usable)
        cam_high = torch.stack([s["cam_high"] for s in usable]).to(device, dtype=model.dtype)
        cam_left = torch.stack([s["cam_left_wrist"] for s in usable]).to(device, dtype=model.dtype)
        cam_right = torch.stack([s["cam_right_wrist"] for s in usable]).to(device, dtype=model.dtype)
        state = torch.stack([s["state"] for s in usable]).to(device, dtype=model.dtype)
        t5_b = t5.unsqueeze(0).expand(B, -1, -1)
        out = model.predict_value(
            state=state, cam_left_wrist=cam_left, cam_right_wrist=cam_right,
            cam_high=cam_high, t5_embeddings=t5_b,
            num_inference_steps=num_inference_steps,
        )
        ys = out["value"].float().cpu().numpy()
        for j in range(len(usable)):
            preds[cursor + idx_local[j]] = float(ys[j])
        cursor += len(chunk)
        if cursor % (batch_size * 5) == 0 or cursor >= len(global_idxs):
            logger.info(f"    inferred {cursor}/{len(global_idxs)}  "
                        f"elapsed {time.time() - t0:.1f}s")
    return preds


# ───────────────────── cam_high raw frames for the video ────────────────────

def load_cam_high_frames(data_path: str, episode_idx: int) -> np.ndarray:
    """Decode the per-episode mp4 under videos/chunk-XXX/observation.images.cam_high/."""
    base = Path(data_path) / "videos"
    # episodes are split into chunks of 1000 by lerobot convention
    chunk_idx = episode_idx // 1000
    cam_dir = base / f"chunk-{chunk_idx:03d}" / "observation.images.cam_high"
    mp4 = cam_dir / f"episode_{episode_idx:06d}.mp4"
    if not mp4.exists():
        raise FileNotFoundError(f"no video at {mp4}")
    container = av.open(str(mp4))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return np.stack(frames)  # [T, H, W, 3]


# ───────────────────────── video rendering ─────────────────────────────────

def render_video(frames, preds_ours, preds_theirs, gt_linear, gt_staged,
                 pred_frame_idxs, ep_len, output_path, fps, title,
                 milestones=None, label_ours="ours", label_theirs="theirs"):
    """Top: cam_high frame. Bottom: dual value curve with GT bands.

    `pred_frame_idxs` are the (sparse) frame indices at which inference was run;
    `preds_ours`/`preds_theirs` are arrays of the same length. GTs are dense per-frame.
    `milestones`: optional list of (start_frame, critical_frame, label) for the
        episode being rendered; if given, draws stage bands + critical-frame
        verticals + a rotated label near each milestone start on the curve panel.
    """
    h_img, w_img = frames[0].shape[:2]
    fig_h = (h_img + h_img // 2 + 60) / 100  # 60 px slack for axes/titles
    fig_w = max(w_img, 560) / 100
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    fig.subplots_adjust(left=0.10, right=0.78, top=0.93, bottom=0.10)
    gs = fig.add_gridspec(2, 1, hspace=0.30, height_ratios=[2, 1])

    ax_v = fig.add_subplot(gs[0, 0])
    ax_v.axis("off")
    ax_v.set_title(title, fontsize=9)
    img_handle = ax_v.imshow(frames[0])

    ax_p = fig.add_subplot(gs[1, 0])
    ax_p.set_xlim(0, ep_len - 1)
    ax_p.set_ylim(-0.05, 1.05)
    ax_p.set_xlabel("frame", fontsize=8)
    ax_p.set_ylabel("value", fontsize=8)
    ax_p.grid(True, alpha=0.3)
    ax_p.tick_params(axis='both', labelsize=7)

    # Milestone bands (drawn first so curves overlay them).
    if milestones:
        N = len(milestones)
        for i, (start, critical, label) in enumerate(milestones):
            next_start = milestones[i + 1][0] if i + 1 < N else ep_len
            # ordinary phase [start, critical) in light blue
            ax_p.axvspan(start, critical, ymin=0.0, ymax=1.0,
                         alpha=0.12, color="#3498db", zorder=0)
            # critical phase [critical, next_start) in light amber
            ax_p.axvspan(critical, next_start, ymin=0.0, ymax=1.0,
                         alpha=0.22, color="#f1c40f", zorder=0)
            # critical-frame vertical marker
            ax_p.axvline(critical, color="#c0392b", linewidth=0.9,
                         alpha=0.65, zorder=1)
            # rotated label inside the ordinary band, near the start
            ax_p.text(start + max(2, (critical - start) * 0.08), 0.92,
                      f"M{i+1}: {label}",
                      rotation=90, fontsize=6, color="#34495e",
                      va="top", ha="left", zorder=2,
                      bbox=dict(facecolor="white", alpha=0.6, edgecolor="none",
                                pad=1.0))

    xs_full = np.arange(ep_len)
    ax_p.plot(xs_full, gt_linear, color="#2e7d32", linestyle="--",
              linewidth=1.2, alpha=0.7, label="GT linear (theirs)")
    ax_p.plot(xs_full, gt_staged, color="#2a4a76", linewidth=1.2,
              alpha=0.7, label="GT staged (ours)")
    line_ours,   = ax_p.plot([], [], color="#c0392b", marker='o',
                             markersize=3, linewidth=1.3,
                             label=f"ŷ {label_ours}")
    line_theirs, = ax_p.plot([], [], color="#f39c12", marker='s',
                             markersize=3, linewidth=1.3,
                             label=f"ŷ {label_theirs}")
    vline = ax_p.axvline(0, linestyle="--", color="gray", alpha=0.6)
    ax_p.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=7)

    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {output_path}")

    pred_xs = np.asarray(pred_frame_idxs)
    T_video = min(len(frames), ep_len)
    for t in range(T_video):
        img_handle.set_data(frames[t])
        n = int(np.searchsorted(pred_xs, t, side='right'))
        if n > 0:
            line_ours.set_data(pred_xs[:n], preds_ours[:n])
            line_theirs.set_data(pred_xs[:n], preds_theirs[:n])
        vline.set_xdata([t, t])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.write(cv2.cvtColor(buf, cv2.COLOR_RGB2BGR))

    writer.release()
    plt.close(fig)
    logger.info(f"video → {output_path}  ({T_video} frames @ {fps} fps)")


# ───────────────────────────── main ────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_ours", required=True)
    ap.add_argument("--config_ours", required=True)
    ap.add_argument("--ckpt_theirs", required=True)
    ap.add_argument("--config_theirs", required=True)
    ap.add_argument("--state_txt_theirs", default=None,
                    help="state_stats.txt saved alongside theirs' exp; "
                         "if given, used for state normalization on the theirs side")
    ap.add_argument("--no_theirs_legacy_scaling", action="store_true",
                    help="skip the (v+1)/2 monkey-patch on theirs' predict_value. "
                         "Set this when theirs is also an MM/ViVa-trained ckpt "
                         "(value head in [0,1]), not the original ViVa repo's ([-1,1]).")
    ap.add_argument("--label_ours", default="ours",
                    help="legend label for the ŷ-of-ours curve (e.g. 'MS5A')")
    ap.add_argument("--label_theirs", default="theirs",
                    help="legend label for the ŷ-of-theirs curve (e.g. 'MS5B')")
    ap.add_argument("--task", choices=["coffee", "towel", "candy"], default="coffee",
                    help="ALOHA task to visualize. Selects data path + T5 embedding; "
                         "ours's state stats stay at its training (coffee) stats, "
                         "and ours's milestones JSONL is only used on coffee.")
    ap.add_argument("--t5_path", default=None,
                    help="override T5 embedding path (default chosen per --task)")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=10,
                    help="run inference every N frames; the curve interpolates linearly between samples")
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_ours = OmegaConf.load(args.config_ours)
    cfg_theirs = OmegaConf.load(args.config_theirs)

    # Theirs config stores wan model paths as repo-relative; rebase them so we
    # can load it from the MM/ViVa cwd. (Ours already uses absolute paths.)
    theirs_repo_root = Path(args.config_theirs).resolve().parent.parent
    for k in ("config_path", "checkpoint_path", "vae_path"):
        v = cfg_theirs.model.wan.get(k, None)
        if v is None or os.path.isabs(str(v)):
            continue
        cfg_theirs.model.wan[k] = str(theirs_repo_root / str(v))
        logger.info(f"  rebased cfg_theirs.model.wan.{k} → {cfg_theirs.model.wan[k]}")

    task_marker = {"coffee": "aloha_static_coffee",
                   "towel":  "aloha_static_towel",
                   "candy":  "aloha_static_candy"}[args.task]
    task_t5_default = {
        "coffee": "/vePFS-East/comp_robot/zundong/ViVa_old/t5_coffee.pt",
        "towel":  "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/fold_shirt.pt",
        "candy":  "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/t5_clean_paper_towel.pt",
    }[args.task]
    t5_path = args.t5_path or task_t5_default

    def _extract_task_path(cfg, marker):
        """Find a data path containing `marker` in either schema:
        flat `dataset.data_paths: [...]` or multi-task `dataset.tasks[*].data_paths`."""
        ds = cfg.dataset
        if "data_paths" in ds:
            for p in list(ds.data_paths):
                if marker in str(p):
                    return str(p)
        if "tasks" in ds:
            for t in list(ds.tasks):
                for p in list(t.data_paths):
                    if marker in str(p):
                        return str(p)
        return None

    # Frame-source data paths (the dataset we're decoding videos and reading samples from).
    ours_data_path = _extract_task_path(cfg_ours, task_marker)
    theirs_data_path = _extract_task_path(cfg_theirs, task_marker)
    if ours_data_path is None:
        # ours was likely trained on coffee only — derive sibling path next to its training data.
        ours_train_path = _extract_task_path(cfg_ours, "aloha_static_") or \
                          str(list(cfg_ours.dataset.data_paths)[0])
        ours_data_path = str(Path(ours_train_path).with_name(task_marker))
        logger.warning(f"ours config has no {task_marker} path; using sibling {ours_data_path}")
    if theirs_data_path is None:
        raise KeyError(f"theirs config has no {task_marker} path")

    # State stats: use each model's training-time stats (NOT the runtime task's stats).
    # For ours, that means coffee stats even when running on towel/candy.
    ours_stats_path = _extract_task_path(cfg_ours, "aloha_static_") or \
                      str(list(cfg_ours.dataset.data_paths)[0])
    logger.info(f"task            : {args.task}  (marker={task_marker})")
    logger.info(f"ours data path  : {ours_data_path}")
    logger.info(f"theirs data path: {theirs_data_path}")
    logger.info(f"ours stats from : {ours_stats_path}  (ours's training data — fixed)")

    # state stats — ours: compute from its TRAINING data (coffee) so normalization
    # matches what ours saw at train time, even when rendering an OOD task.
    logger.info(f"Computing state stats for ours from {ours_stats_path} …")
    ours_state_stats = compute_dataset_state_stats([ours_stats_path])
    if args.state_txt_theirs and os.path.exists(args.state_txt_theirs):
        theirs_state_stats = load_state_txt(args.state_txt_theirs)
        logger.info(f"theirs state stats ← {args.state_txt_theirs}")
    else:
        logger.info("Computing state stats for theirs data path …")
        theirs_state_stats = compute_dataset_state_stats([theirs_data_path])

    # ours dataset (with milestone jsonl for staged GT)
    vd = cfg_ours.dataset.get("value_design", {})
    value_design = {
        "num_stages": int(vd.get("num_stages", 1)),
        "ordinary_steps": int(vd.get("ordinary_steps", 1)),
        "critical_steps": int(vd.get("critical_steps", 1)),
        "v_stage": float(vd.get("v_stage", 1.0)),
    }
    # Milestones JSONL only applies for the coffee task (file is coffee-specific).
    milestones_jsonl = getattr(cfg_ours.dataset, "milestones_jsonl", None)
    if args.task != "coffee":
        if milestones_jsonl:
            logger.info(f"task={args.task} → skipping coffee-specific milestones JSONL "
                        f"({milestones_jsonl}); GT_staged will use synthetic stages.")
        milestones_jsonl = None
    ds_ours = VivaDataset(
        data_paths=[ours_data_path],
        video_height=cfg_ours.common.video_height,
        video_width=cfg_ours.common.video_width,
        state_stats=ours_state_stats,
        future_offset=int(getattr(cfg_ours.dataset, "future_offset", 50)),
        value_design=value_design,
        milestones_jsonl=str(milestones_jsonl) if milestones_jsonl else None,
    )
    ds_theirs = VivaDataset(
        data_paths=[theirs_data_path],
        video_height=cfg_theirs.common.video_height,
        video_width=cfg_theirs.common.video_width,
        state_stats=theirs_state_stats,
        future_offset=int(getattr(cfg_theirs.dataset, "future_offset", 50)),
    )

    # episode bookkeeping (use ours; both should agree on coffee ep 0 length)
    ep_lens = ds_ours._subdataset_episode_lengths[0]
    if args.episode >= len(ep_lens):
        raise ValueError(f"episode {args.episode} out of range (have {len(ep_lens)})")
    ep_len = ep_lens[args.episode]
    global_start_ours = sum(ep_lens[:args.episode])
    ep_lens_t = ds_theirs._subdataset_episode_lengths[0]
    global_start_theirs = sum(ep_lens_t[:args.episode])
    logger.info(f"episode {args.episode}: length={ep_len}")

    # frame indices to infer at (always include first + last)
    frame_idxs = list(range(0, ep_len, args.frame_stride))
    if frame_idxs[-1] != ep_len - 1:
        frame_idxs.append(ep_len - 1)
    g_ours = [global_start_ours + f for f in frame_idxs]
    g_theirs = [global_start_theirs + f for f in frame_idxs]

    # dense GT
    gt_linear = np.zeros(ep_len, dtype=np.float32)
    gt_staged = np.zeros(ep_len, dtype=np.float32)
    for f in range(ep_len):
        gt_linear[f] = (ep_len - 1 - f) / max(ep_len - 1, 1)
        gt_staged[f], _ = ds_ours._compute_value(
            int(f), int(ep_len), episode_idx=int(args.episode))

    # T5
    t5 = torch.load(t5_path, map_location="cpu", weights_only=False)
    logger.info(f"t5: {tuple(t5.shape)} from {t5_path}")

    # ── inference: ours ──
    logger.info("=" * 60)
    logger.info(f"OURS ← {args.ckpt_ours}")
    ours_model = _load_model_sharded(args.ckpt_ours, cfg_ours, args.device)
    t5_o = t5.to(args.device, dtype=ours_model.dtype)
    preds_ours = run_predict(ours_model, ds_ours, g_ours, t5_o,
                             args.device, args.num_inference_steps, args.batch_size)
    del ours_model
    torch.cuda.empty_cache()

    # ── inference: theirs (legacy value rescaling) ──
    logger.info("=" * 60)
    logger.info(f"THEIRS ← {args.ckpt_theirs}")
    theirs_model = _load_model_sharded(args.ckpt_theirs, cfg_theirs, args.device)
    if not args.no_theirs_legacy_scaling:
        theirs_model.predict_value = MethodType(_predict_value_legacy, theirs_model)
    else:
        logger.info("  skipping (v+1)/2 legacy rescaling on theirs (--no_theirs_legacy_scaling)")
    t5_t = t5.to(args.device, dtype=theirs_model.dtype)
    preds_theirs = run_predict(theirs_model, ds_theirs, g_theirs, t5_t,
                               args.device, args.num_inference_steps, args.batch_size)
    del theirs_model
    torch.cuda.empty_cache()

    # ── raw frames for the video panel ──
    frames = load_cam_high_frames(ours_data_path, args.episode)
    logger.info(f"loaded {len(frames)} cam_high frames")

    # ── milestones (only when JSONL was actually loaded — coffee task only) ──
    episode_milestones = load_milestones_with_labels(milestones_jsonl, args.episode) \
        if milestones_jsonl else None
    if episode_milestones:
        logger.info(f"milestones for ep{args.episode}: "
                    + ", ".join(f"[{s}→{c}: {lbl}]" for s, c, lbl in episode_milestones))
    else:
        logger.info(f"no milestones for ep{args.episode} (task={args.task})")

    # ── render ──
    title = (f"ALOHA {args.task} ep{args.episode}  |  {args.label_ours} vs {args.label_theirs}  "
             f"(K={args.num_inference_steps}, stride={args.frame_stride})")
    render_video(frames=frames, preds_ours=preds_ours, preds_theirs=preds_theirs,
                 gt_linear=gt_linear, gt_staged=gt_staged,
                 pred_frame_idxs=frame_idxs, ep_len=ep_len,
                 output_path=args.out, fps=args.fps, title=title,
                 milestones=episode_milestones,
                 label_ours=args.label_ours, label_theirs=args.label_theirs)

    npz = Path(args.out).with_suffix(".npz")
    npz_extra = {}
    if episode_milestones:
        npz_extra["milestones_start"] = np.array([s for s, _, _ in episode_milestones], dtype=np.int32)
        npz_extra["milestones_critical"] = np.array([c for _, c, _ in episode_milestones], dtype=np.int32)
        npz_extra["milestones_label"] = np.array([lbl for _, _, lbl in episode_milestones])
    np.savez(npz,
             frame_idxs=np.array(frame_idxs),
             preds_ours=preds_ours,
             preds_theirs=preds_theirs,
             gt_linear=gt_linear,
             gt_staged=gt_staged,
             **npz_extra)
    logger.info(f"preds → {npz}")
    logger.info("done.")


if __name__ == "__main__":
    main()
