"""Video version of visualize_three_modules.py.

For one episode, write an mp4 where each frame shows:
    LEFT  - the episode's cam_high frame
    RIGHT - the GT value (blue, left axis) and sim score (red, right axis)
            curves with a vertical marker tracking the current frame index,
            plus the yellow critical bands and stage-boundary dotted lines.

Usage (no-viva fast mode):
    python visualize_three_modules_video.py \\
        --sim-ckpt   data/exps/.../sim_step_500.pt \\
        --viva-cfg   config/train_repro_coffee_ms_v4.yaml \\
        --episode    0  --stride 1  \\
        --output     data/exps/.../viz_ep0.mp4
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from similarity_model import SimilarityModule
from viva_dataset import VivaDataset

# reuse helpers
from visualize_three_modules import (
    _build_dataset, _episode_indices, _sample_to_tensors,
    _stage_for_frame, _load_similarity_module, _sim_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("viz3.video")


def _render_curve(frames, gt_values, sim_scores, pairs, ep_len,
                  fig_w_px: int, fig_h_px: int):
    """Render the static curve plot once as a numpy BGR image."""
    dpi = 100
    fig = plt.figure(figsize=(fig_w_px / dpi, fig_h_px / dpi), dpi=dpi)
    ax1 = fig.add_axes([0.10, 0.13, 0.82, 0.78])

    ax1.set_xlabel("frame index", fontsize=11)
    ax1.set_ylabel("value (module 1)", color="#1f4e90", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#1f4e90")
    ax1.set_ylim(-0.05, 1.10)
    ax1.plot(frames, gt_values, color="#1f4e90", lw=1.6, label="GT value (ramp)")

    ax2 = ax1.twinx()
    ax2.set_ylabel("similarity (module 2)", color="#9c2a2a", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#9c2a2a")
    ax2.set_ylim(-1.05, 1.05)
    ax2.plot(frames, sim_scores, color="#9c2a2a", lw=1.6, marker="s", ms=2.5,
             label="sim(image, current_state)")

    for k, (s, c) in enumerate(pairs):
        ax1.axvline(s, color="#555", ls=":", lw=0.6)
        ax1.axvline(c, color="#888", ls=":", lw=0.6)
        next_s = pairs[k+1][0] if k+1 < len(pairs) else ep_len
        ax1.axvspan(c, next_s, color="#fce7b4", alpha=0.35,
                    label="critical phase" if k == 0 else None)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgb = np.asarray(canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), ax1, ax2


def _ax_to_pixel_x(ax1, value, fig_w_px, fig_h_px):
    """Convert a data-x value to pixel x in the rendered image."""
    xlim = ax1.get_xlim()
    # bbox in figure-relative coords (0..1 of figure width)
    bbox = ax1.get_position()
    x0_px = bbox.x0 * fig_w_px
    x1_px = bbox.x1 * fig_w_px
    frac = (value - xlim[0]) / (xlim[1] - xlim[0])
    return int(round(x0_px + frac * (x1_px - x0_px)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-ckpt", required=True)
    ap.add_argument("--viva-cfg", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1,
                    help="Sub-sample frames to keep the video shorter (default 1 = every frame).")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cam-h", type=int, default=480, help="output height (px)")
    ap.add_argument("--curve-w", type=int, default=860, help="curve panel width (px)")
    args = ap.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    viva_cfg = OmegaConf.load(args.viva_cfg)
    dataset = _build_dataset(viva_cfg)
    g_start, ep_len = _episode_indices(dataset, args.episode)
    pairs = dataset._episode_milestones[args.episode]
    sim_module = _load_similarity_module(args.sim_ckpt, device)

    logger.info(f"Episode {args.episode}: g_start={g_start}, length={ep_len}, "
                f"stages={pairs}")

    # ----- precompute curves -----
    frames = list(range(0, ep_len, args.stride))
    gt_values, sim_scores, cam_high_imgs, milestone_imgs, stage_idxs = [], [], [], [], []
    _ms_cache: dict[int, np.ndarray] = {}
    for f in frames:
        sample = _sample_to_tensors(dataset, g_start + f)
        # GT ramp
        gt_v, _ = dataset._compute_value(f, ep_len, args.episode)
        gt_values.append(float(gt_v))

        # milestone image (GT) — module-3 source. Cache by ms_frame so we only
        # decode each milestone-frame cam_high once.
        stg = _stage_for_frame(dataset, args.episode, f, ep_len)
        ms_frame = stg[3]
        if ms_frame not in _ms_cache:
            ms_sample = _sample_to_tensors(dataset, g_start + ms_frame)
            _ms_cache[ms_frame] = ms_sample["cam_high"]
        ms_image = _ms_cache[ms_frame]
        sim_scores.append(_sim_score(sim_module, ms_image, sample["state"], device))

        # cam_high to BGR uint8 for video panel
        img = sample["cam_high"].permute(1, 2, 0).numpy()
        img = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8)
        cam_high_imgs.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        # Milestone image panel (same ms_image as the one fed into the sim head)
        ms_np = ms_image.permute(1, 2, 0).numpy()
        ms_np = (np.clip(ms_np, 0.0, 1.0) * 255).astype(np.uint8)
        milestone_imgs.append(cv2.cvtColor(ms_np, cv2.COLOR_RGB2BGR))
        stage_idxs.append(stg[0])

        if f % 100 == 0:
            logger.info(f"precomputed frame {f}/{ep_len}")

    # ----- compose layout: cam_now | milestone_target | curves -----
    h = args.cam_h
    cam_w = int(round(cam_high_imgs[0].shape[1] * h / cam_high_imgs[0].shape[0]))
    ms_w = cam_w
    curve_w = args.curve_w
    out_w = cam_w + ms_w + curve_w

    curve_img, ax1, _ = _render_curve(frames, gt_values, sim_scores,
                                       pairs, ep_len, curve_w, h)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out), fourcc, args.fps, (out_w, h))
    if not writer.isOpened():
        raise RuntimeError(f"failed to open VideoWriter for {out}")

    for i, f in enumerate(frames):
        cam = cv2.resize(cam_high_imgs[i], (cam_w, h), interpolation=cv2.INTER_AREA)
        ms = cv2.resize(milestone_imgs[i], (ms_w, h), interpolation=cv2.INTER_AREA)
        panel = curve_img.copy()
        # vertical marker at current frame
        x_px = _ax_to_pixel_x(ax1, f, curve_w, h)
        cv2.line(panel, (x_px, 0), (x_px, h - 1), (40, 40, 40), 1)

        # numeric overlay on cam_now
        v = gt_values[i]
        s = sim_scores[i]
        cv2.putText(cam, f"frame {f}/{ep_len-1}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(cam, "cam_high  (now)", (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(cam, f"value={v:.3f}", (10, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 2, cv2.LINE_AA)

        # overlay on milestone image
        sk = stage_idxs[i] + 1
        cv2.putText(ms, f"milestone target  stage {sk}/{len(pairs)}", (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(ms, f"sim={s:+.3f}", (10, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 2, cv2.LINE_AA)

        frame_out = np.hstack([cam, ms, panel])
        writer.write(frame_out)

    writer.release()
    logger.info(f"Wrote {out}  ({len(frames)} frames at {args.fps} fps "
                f"= {len(frames)/args.fps:.1f}s)")


if __name__ == "__main__":
    main()
