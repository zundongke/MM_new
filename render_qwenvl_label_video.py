"""Video: cam_high + Qwen-VL label panel (stages + critical_windows + SES GT)
for one aloha episode, with a moving red cursor.

Layout:
  ┌─────────────────────┬─────────────────────────────────────┐
  │                     │  Qwen-VL stages + critical_windows  │
  │   cam_high          │  (gripper signal + stage starts)    │
  │   episode N         ├─────────────────────────────────────┤
  │   (live frame)      │  SES GT value curve + cursor        │
  └─────────────────────┴─────────────────────────────────────┘
"""
import sys, os, json, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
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
JSONL = f"{MM}/data/exps/sim-TA0509-prep-0520.0850/milestones_3task_qwenvl.jsonl"

TASK_INFO = {
    "towel":  ("aloha_static_towel",  0,   "tab:orange"),
    "candy":  ("aloha_static_candy",  100, "tab:green"),
    "coffee": ("aloha_static_coffee", 200, "tab:blue"),
}


def smooth(x, w=10):
    if w <= 1: return x
    pad = w // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(w)/w, mode="valid")[:len(x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASK_INFO.keys()))
    ap.add_argument("--episode", type=int, default=0, help="local episode index 0..49")
    ap.add_argument("--out_fps", type=int, default=15)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    lerobot_name, offset, color = TASK_INFO[args.task]
    ep_global = args.episode + offset

    # Find this episode in the merged JSONL
    by_ep = {}
    for line in open(JSONL):
        d = json.loads(line)
        by_ep[d["episode_idx"]] = d
    if ep_global not in by_ep:
        raise SystemExit(f"ep_global {ep_global} ({args.task} ep {args.episode}) not in {JSONL} (might have been a Qwen-VL parse failure)")
    row = by_ep[ep_global]
    milestones = row["milestones"]
    T = row["n_frames"]

    # Build VivaDataset to evaluate SES GT
    cfg = OmegaConf.load(f"{MM}/config/train_viva-AlohaCofSES-3task-SMOKE.yaml")
    vd = cfg.dataset.value_design
    ds = VivaDataset(
        data_paths=[f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_{t}"
                    for t in ["towel", "candy", "coffee"]],
        video_height=cfg.common.video_height, video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.future_offset),
        value_design=dict(num_stages=int(vd.num_stages), ordinary_steps=int(vd.ordinary_steps),
                          critical_steps=int(vd.critical_steps), v_stage=float(vd.v_stage),
                          future_state_rule=str(vd.future_state_rule),
                          multi_critical=bool(vd.get('multi_critical', False)),
                          formulation=str(vd.formulation)),
        milestones_jsonl=JSONL,
        subdataset_ep_offsets=[0, 100, 200],
    )
    v_gt = np.array([ds._compute_value(t, T, ep_global)[0] for t in range(T)])

    # gripper signals
    df = pd.read_parquet(
        f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
        f"/data/chunk-000/episode_{args.episode:06d}.parquet")
    state = np.stack(df["observation.state"].values).astype(float)
    g_left  = smooth(state[:, 6], 10)
    g_right = smooth(state[:, 13], 10)

    # cam_high video
    import torchvision
    video_path = (f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
                  f"/videos/chunk-000/observation.images.cam_high/episode_{args.episode:06d}.mp4")
    frames_t, _, info = torchvision.io.read_video(video_path, pts_unit="sec")
    frames_np = frames_t.numpy()
    src_fps = float(info.get("video_fps", 50.0))
    n_total_src = len(frames_np)
    src_idxs = np.linspace(0, n_total_src - 1,
                            num=int(round(n_total_src / src_fps * args.out_fps))).astype(int)

    # Figure
    fig = plt.figure(figsize=(14, 6), dpi=110)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1], hspace=0.42, wspace=0.18)
    ax_video = fig.add_subplot(gs[:, 0]); ax_video.axis("off")
    ax_grip = fig.add_subplot(gs[0, 1])
    ax_gt   = fig.add_subplot(gs[1, 1])

    img_handle = ax_video.imshow(frames_np[0])
    ax_video.set_title(f"{args.task}  ep {args.episode}  (frame 0/{T-1})  ·  Qwen-VL labels", fontsize=10)
    title_h = ax_video.title

    # gripper panel
    ax_grip.plot(np.arange(T), g_left,  color="tab:purple", lw=1.4, label="state[6] (L gripper)")
    ax_grip.plot(np.arange(T), g_right, color="tab:brown",  lw=1.4, label="state[13] (R gripper)", alpha=0.8)
    for m in milestones:
        if m["start_frame"] > 0:
            ax_grip.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
        for s, e in m["critical_windows"]:
            ax_grip.axvspan(s, e, color="orange", alpha=0.20)
    ax_grip.set_xlim(0, T - 1); ax_grip.grid(alpha=0.3)
    ax_grip.set_title("Gripper signal + Qwen-VL stage starts (red) + critical_windows (orange)", fontsize=9)
    ax_grip.legend(loc="upper right", fontsize=7)
    ln_g = ax_grip.axvline(0, color="red", lw=1.4)

    # GT panel
    ax_gt.plot(np.arange(T), v_gt, color=color, lw=1.8, label=f"SES GT (μ={v_gt.mean():.2f})")
    for m in milestones:
        if m["start_frame"] > 0:
            ax_gt.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
        for s, e in m["critical_windows"]:
            ax_gt.axvspan(s, e, color="orange", alpha=0.20)
    ax_gt.set_xlim(0, T - 1); ax_gt.set_ylim(-0.05, 1.10); ax_gt.grid(alpha=0.3)
    ax_gt.set_xlabel("frame t")
    ax_gt.set_title("SES GT value curve (bounded in [0, 1])", fontsize=9)
    ax_gt.legend(loc="upper left", fontsize=8)
    ln_v = ax_gt.axvline(0, color="red", lw=1.4)
    dot_v = ax_gt.plot([0], [v_gt[0]], "o", color="red", ms=7, mec="white", mew=1.0)[0]

    # Stage labels as text strip at top of GT panel
    for m in milestones:
        ax_gt.text(m["start_frame"] + 5, 1.05, m["label"][:18], fontsize=7,
                   color="black", rotation=0, ha="left", va="top")

    def update(i):
        src_t = src_idxs[i]
        ep_frame = int(round(src_t * (T - 1) / max(n_total_src - 1, 1)))
        ep_frame = max(0, min(T - 1, ep_frame))
        img_handle.set_data(frames_np[src_t])
        title_h.set_text(f"{args.task}  ep {args.episode}  (frame {ep_frame}/{T-1})  ·  Qwen-VL labels")
        ln_g.set_xdata([ep_frame, ep_frame])
        ln_v.set_xdata([ep_frame, ep_frame])
        dot_v.set_data([ep_frame], [v_gt[ep_frame]])
        return [img_handle, title_h, ln_g, ln_v, dot_v]

    anim = animation.FuncAnimation(fig, update, frames=len(src_idxs),
                                   interval=1000 / args.out_fps, blit=False)
    out_path = args.out or f"{MM}/data/exps/sim-TA0509-prep-0520.0850/qwenvl_label_video_{args.task}_ep{args.episode}.mp4"
    print(f"encoding → {out_path}")
    writer = animation.FFMpegWriter(fps=args.out_fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(out_path, writer=writer)
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
