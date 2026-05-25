"""Video of aloha-coffee episode + 4-model value-curve trace with a moving cursor.

Layout per frame of output mp4:
  ┌─────────────────────────┬─────────────────────────────┐
  │                         │   V1ms (ours)               │
  │   robot video frame     │   curve + cursor (red dot)  │
  │   (cam_high)            ├─────────────────────────────┤
  │                         │   V2md (ours)               │
  │                         │   ...                       │
  │                         ├─────────────────────────────┤
  │                         │   V3fd (ours)               │
  │                         │   ...                       │
  │                         ├─────────────────────────────┤
  │                         │   baseline ViVa             │
  │                         │   ...                       │
  └─────────────────────────┴─────────────────────────────┘

Predictions come from the existing strided-30 sweeps; we linearly interpolate
between them to give a smooth running curve.  Output is encoded at fps=15
for compactness (the source is 50 fps; downsample for size).
"""
import sys, os, argparse, subprocess, tempfile
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
# point matplotlib at the bundled ffmpeg (no system ffmpeg installed)
try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

ROOT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/eval_three_versions"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def gt_curve(config_path, ep_idx, n_strided=30):
    cfg = OmegaConf.load(config_path)
    if hasattr(cfg.dataset, "value_design"):
        vd = cfg.dataset.value_design
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.future_offset),
                         value_design=dict(num_stages=int(vd.num_stages),
                                           ordinary_steps=int(vd.ordinary_steps),
                                           critical_steps=int(vd.critical_steps),
                                           v_stage=float(vd.v_stage),
                                           future_state_rule=str(vd.future_state_rule),
                                           multi_critical=bool(vd.get('multi_critical', False))),
                         milestones_jsonl=cfg.dataset.milestones_jsonl)
    else:
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.get('future_offset', 50)))
    ep_len = int(ds._subdataset_episode_lengths[0][ep_idx])
    gt_full = np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)])
    cws = ds._episode_critical_windows.get(ep_idx, []) if hasattr(ds, "_episode_critical_windows") else []
    step = (ep_len - 1) / (n_strided - 1)
    strided_idx = np.array([int(round(i * step)) for i in range(n_strided)])
    return gt_full, strided_idx, ep_len, cws


def find_episode_video(ep_idx):
    """Locate the cam_high mp4 for one aloha-coffee episode in the lerobot dataset layout."""
    candidates = [
        f"{COFFEE}/videos/chunk-000/observation.images.cam_high/episode_{ep_idx:06d}.mp4",
        f"{COFFEE}/videos/observation.images.cam_high/episode_{ep_idx:06d}.mp4",
    ]
    for p in candidates:
        if os.path.exists(p): return p
    # fallback: search
    import glob
    matches = glob.glob(f"{COFFEE}/videos/**/cam_high/episode_{ep_idx:06d}.mp4", recursive=True)
    if matches: return matches[0]
    matches = glob.glob(f"{COFFEE}/**/episode_{ep_idx:06d}.mp4", recursive=True)
    cam_high = [m for m in matches if "cam_high" in m]
    return cam_high[0] if cam_high else (matches[0] if matches else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--out_fps", type=int, default=15)
    ap.add_argument("--max_frames", type=int, default=None,
                    help="cap the video length (for quick smoke renders)")
    args = ap.parse_args()
    EP = args.episode

    # Predictions (strided 30 frames each)
    arr = {
        "V1ms":      np.load(f"{ROOT}/full_V1ms_step2500_K1.npz")["se_curves"][EP],
        "V2md":      np.load(f"{ROOT}/full_V2md_step2500_K1.npz")["se_curves"][EP],
        "V3fd":      np.load(f"{ROOT}/full_V3fd_step2500_K1.npz")["se_curves"][EP],
        "baseline":  np.load(f"{ROOT}/full_ViVa_step3000_K1.npz")["se_curves"][EP],
    }
    cfg_ours = "/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml"
    cfg_base = "/vePFS-East/comp_robot/zundong/ViVa/config/train_full_repro.yaml"
    gt_v, strided_idx, ep_len, cws = gt_curve(cfg_ours, EP)
    gt_b, _, _, _ = gt_curve(cfg_base, EP)

    # Interpolate predictions to dense per-frame
    def interp(arr_strided):
        return np.interp(np.arange(ep_len), strided_idx, arr_strided)
    dense_pred = {k: interp(v) for k, v in arr.items()}
    dense_gt   = {"V1ms": gt_v, "V2md": gt_v, "V3fd": gt_v, "baseline": gt_b}
    colors = {"V1ms": "tab:blue", "V2md": "tab:green", "V3fd": "tab:purple", "baseline": "tab:red"}
    titles = {
        "V1ms": "V1ms (ours)  milestone_fixed",
        "V2md": "V2md (ours)  milestone_during_critical",
        "V3fd": "V3fd (ours)  fragment_end_during_critical",
        "baseline": "baseline ViVa  legacy linear",
    }
    order = ["V1ms", "V2md", "V3fd", "baseline"]

    # Read source video frames
    video_path = find_episode_video(EP)
    if not video_path:
        print(f"ERROR: cam_high mp4 for episode {EP} not found"); return
    print(f"source video: {video_path}")
    import torchvision
    # torchvision.io.read_video returns (frames_THWC_uint8, audio, info)
    frames_t, _, info = torchvision.io.read_video(video_path, pts_unit="sec")
    frames_np = frames_t.numpy()                   # (T, H, W, 3) uint8
    src_fps = float(info.get("video_fps", 50.0))

    n_total_src = len(frames_np)
    out_fps = args.out_fps
    src_idxs_used = np.linspace(0, n_total_src - 1,
                                 num=int(round(n_total_src / src_fps * out_fps))).astype(int)
    if args.max_frames: src_idxs_used = src_idxs_used[: args.max_frames]
    print(f"source: {n_total_src} frames @ {src_fps} fps → output: {len(src_idxs_used)} frames @ {out_fps} fps")

    # Figure layout
    fig = plt.figure(figsize=(14, 6), dpi=110)
    gs = fig.add_gridspec(4, 2, width_ratios=[1.2, 1], hspace=0.5, wspace=0.15)
    ax_video = fig.add_subplot(gs[:, 0])
    ax_video.axis("off")
    ax_curves = [fig.add_subplot(gs[i, 1]) for i in range(4)]

    # Pre-plot static elements
    img_handle = ax_video.imshow(frames_np[0])
    ax_video.set_title(f"aloha-coffee  episode {EP}  (frame 0/{ep_len-1})", fontsize=10)
    title_handle = ax_video.title

    cursor_lines = []
    cursor_dots  = []
    for ax, name in zip(ax_curves, order):
        ax.plot(np.arange(ep_len), dense_gt[name], "--", color="gray", lw=0.9, alpha=0.6, label="GT")
        ax.plot(np.arange(ep_len), dense_pred[name], "-", color=colors[name], lw=1.4,
                label=f"pred ({name})")
        for (s, e) in cws:
            if name != "baseline":
                ax.axvspan(s, e, color="orange", alpha=0.12)
        ax.set_xlim(0, ep_len - 1); ax.set_ylim(-0.05, 1.25)
        ax.set_title(titles[name], fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=7)
        ln = ax.axvline(0, color="red", lw=1.2)
        dot = ax.plot([0], [dense_pred[name][0]], "o", color="red", ms=7,
                       mec="white", mew=1.0)[0]
        cursor_lines.append(ln); cursor_dots.append(dot)

    def update(frame_i):
        src_t = src_idxs_used[frame_i]
        # map source-video frame -> aloha episode frame (clamp to [0, ep_len-1])
        ep_frame = int(round(src_t * (ep_len - 1) / max(n_total_src - 1, 1)))
        ep_frame = max(0, min(ep_len - 1, ep_frame))
        img_handle.set_data(frames_np[src_t])
        title_handle.set_text(f"aloha-coffee  episode {EP}  (frame {ep_frame}/{ep_len-1})")
        for ln, dot, name in zip(cursor_lines, cursor_dots, order):
            ln.set_xdata([ep_frame, ep_frame])
            dot.set_data([ep_frame], [dense_pred[name][ep_frame]])
        return [img_handle, title_handle, *cursor_lines, *cursor_dots]

    anim = animation.FuncAnimation(fig, update, frames=len(src_idxs_used),
                                   interval=1000 / out_fps, blit=False)
    out_path = args.out or f"{ROOT}/value_video_ep{EP}.mp4"
    print(f"encoding → {out_path}")
    writer = animation.FFMpegWriter(fps=out_fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    try:
        anim.save(out_path, writer=writer)
    except Exception as e:
        print(f"ffmpeg writer failed ({e}); falling back to PillowWriter / .gif")
        gif_path = out_path.rsplit(".", 1)[0] + ".gif"
        anim.save(gif_path, writer=animation.PillowWriter(fps=out_fps))
        out_path = gif_path
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
