"""One video with the cam_high + 3 SES variants' value curves (all step-5000).

Layout per frame:
  ┌─────────────────────┬───────────────────────────────────┐
  │                     │  V1ms-SES @ step 5000  (blue)     │
  │   cam_high          ├───────────────────────────────────┤
  │   aloha-coffee      │  V2md-SES @ step 5000  (green)    │
  │   episode N         ├───────────────────────────────────┤
  │                     │  V3fd-SES @ step 5000  (purple)   │
  └─────────────────────┴───────────────────────────────────┘

GT (dashed gray) is the SAME `staged_equal_split` curve in all 3 panels.
Cursor moves through each panel together as the cam_high video plays.
"""
import sys, os, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"
ROOT = f"{MM}/data/exps/eval_three_versions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out_fps", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EP = args.episode

    # Step-5000 K=10 SES predictions for all 3 variants
    v1 = np.load(f"{ROOT}/v1ms_SES_step5000_K10_ep{EP}.npz")
    v2 = np.load(f"{ROOT}/v2md_SES_step5000_K10_ep{EP}.npz")
    v3 = np.load(f"{ROOT}/v3fd_SES_step5000_K10_ep{EP}.npz")

    # Shared SES GT (same formula across V1ms/V2md/V3fd)
    cfg = OmegaConf.load(f"{MM}/config/train_viva-AlohaCofSES-V1ms-0521.0958.yaml")
    vd = cfg.dataset.value_design
    ds = VivaDataset(
        data_paths=[COFFEE], video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.future_offset),
        value_design=dict(num_stages=int(vd.num_stages),
                          ordinary_steps=int(vd.ordinary_steps),
                          critical_steps=int(vd.critical_steps),
                          v_stage=float(vd.v_stage),
                          future_state_rule=str(vd.future_state_rule),
                          multi_critical=bool(vd.get('multi_critical', False)),
                          formulation=str(vd.formulation)),
        milestones_jsonl=cfg.dataset.milestones_jsonl,
    )
    ep_len = int(ds._subdataset_episode_lengths[0][EP])
    cws = ds._episode_critical_windows.get(EP, [])
    gt_full = np.array([ds._compute_value(t, ep_len, EP)[0] for t in range(ep_len)])

    dense = {
        "v1": np.interp(np.arange(ep_len), v1["frame_idxs"], v1["preds"]),
        "v2": np.interp(np.arange(ep_len), v2["frame_idxs"], v2["preds"]),
        "v3": np.interp(np.arange(ep_len), v3["frame_idxs"], v3["preds"]),
    }
    titles = {
        "v1": "V1ms-SES  ·  milestone_fixed                ·  step 5000",
        "v2": "V2md-SES  ·  milestone_during_critical      ·  step 5000",
        "v3": "V3fd-SES  ·  fragment_end_during_critical   ·  step 5000",
    }
    colors = {"v1": "tab:blue", "v2": "tab:green", "v3": "tab:purple"}
    order = ["v1", "v2", "v3"]

    # Source video
    import torchvision
    video_path = f"{COFFEE}/videos/chunk-000/observation.images.cam_high/episode_{EP:06d}.mp4"
    frames_t, _, info = torchvision.io.read_video(video_path, pts_unit="sec")
    frames_np = frames_t.numpy()
    src_fps = float(info.get("video_fps", 50.0))
    n_total_src = len(frames_np)
    src_idxs_used = np.linspace(0, n_total_src - 1,
                                 num=int(round(n_total_src / src_fps * args.out_fps))).astype(int)

    fig = plt.figure(figsize=(14, 6), dpi=110)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], hspace=0.45, wspace=0.15)
    ax_video = fig.add_subplot(gs[:, 0]); ax_video.axis("off")
    axes = [fig.add_subplot(gs[i, 1]) for i in range(3)]

    img_handle = ax_video.imshow(frames_np[0])
    ax_video.set_title(f"aloha-coffee ep {EP}  (frame 0/{ep_len-1})  ·  SES@5k, K=10", fontsize=10)
    title_h = ax_video.title

    cursors = []
    for ax, key in zip(axes, order):
        ax.plot(np.arange(ep_len), gt_full, "--", color="gray", lw=0.9, alpha=0.6, label="GT (staged_equal_split)")
        ax.plot(np.arange(ep_len), dense[key], "-", color=colors[key], lw=1.5,
                label=f"pred  (f0={dense[key][0]:.2f}, μ={dense[key].mean():.2f})")
        for s, e in cws: ax.axvspan(s, e, color="orange", alpha=0.12)
        ax.set_xlim(0, ep_len - 1); ax.set_ylim(-0.05, 1.25)
        ax.set_title(titles[key], fontsize=9)
        ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7)
        ln = ax.axvline(0, color="red", lw=1.2)
        dot = ax.plot([0], [dense[key][0]], "o", color="red", ms=6, mec="white", mew=1.0)[0]
        cursors.append((ln, dot, dense[key]))
    axes[-1].set_xlabel("frame t")

    def update(frame_i):
        src_t = src_idxs_used[frame_i]
        ep_frame = int(round(src_t * (ep_len - 1) / max(n_total_src - 1, 1)))
        ep_frame = max(0, min(ep_len - 1, ep_frame))
        img_handle.set_data(frames_np[src_t])
        title_h.set_text(f"aloha-coffee ep {EP}  (frame {ep_frame}/{ep_len-1})  ·  SES@5k, K=10")
        out = [img_handle, title_h]
        for ln, dot, dense_arr in cursors:
            ln.set_xdata([ep_frame, ep_frame])
            dot.set_data([ep_frame], [dense_arr[ep_frame]])
            out += [ln, dot]
        return out

    anim = animation.FuncAnimation(fig, update, frames=len(src_idxs_used),
                                   interval=1000 / args.out_fps, blit=False)
    out_path = args.out or f"{ROOT}/value_video_three_variants_SES5k_ep{EP}.mp4"
    print(f"encoding → {out_path}")
    writer = animation.FFMpegWriter(fps=args.out_fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(out_path, writer=writer)
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
