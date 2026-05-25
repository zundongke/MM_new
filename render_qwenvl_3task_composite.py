"""One video with 3 tasks (towel / candy / coffee) running in parallel —
each row shows: cam_high frame + label panel (gripper + SES GT) for one
episode of that task.  Episodes are speed-scaled to a common output duration.

Layout:
  ┌─────────────────┬──────────────────────────────────────┐
  │  towel cam_high │  towel gripper + Qwen-VL labels      │
  │                 │  towel SES GT curve + cursor         │
  ├─────────────────┼──────────────────────────────────────┤
  │  candy cam_high │  candy gripper + Qwen-VL labels      │
  │                 │  candy SES GT curve + cursor         │
  ├─────────────────┼──────────────────────────────────────┤
  │  coffee cam_high│  coffee gripper + Qwen-VL labels     │
  │                 │  coffee SES GT curve + cursor        │
  └─────────────────┴──────────────────────────────────────┘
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
TASKS = [
    ("towel",  "aloha_static_towel",  0,   "tab:orange"),
    ("candy",  "aloha_static_candy",  100, "tab:green"),
    ("coffee", "aloha_static_coffee", 200, "tab:blue"),
]


def smooth(x, w=10):
    if w <= 1: return x
    pad = w // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(w)/w, mode="valid")[:len(x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0, help="local episode index per task")
    ap.add_argument("--out_fps", type=int, default=15)
    ap.add_argument("--out_duration", type=float, default=18.0,
                    help="common output video duration in seconds")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Load merged JSONL into ep_idx → row
    by_ep = {}
    for line in open(JSONL):
        d = json.loads(line)
        by_ep[d["episode_idx"]] = d

    # Build VivaDataset (for SES GT)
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

    # Per-task: load cam_high frames, gripper, milestones, SES GT
    import torchvision
    rows = []      # one dict per task
    for task, lerobot_name, offset, color in TASKS:
        ep_global = args.episode + offset
        if ep_global not in by_ep:
            print(f"warning: {task} ep {args.episode} (global {ep_global}) missing from JSONL; skipping")
            continue
        meta = by_ep[ep_global]
        T = meta["n_frames"]
        # frames
        mp4 = (f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
               f"/videos/chunk-000/observation.images.cam_high/episode_{args.episode:06d}.mp4")
        frames_t, _, info = torchvision.io.read_video(mp4, pts_unit="sec")
        frames_np = frames_t.numpy()
        # gripper
        pq = (f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
              f"/data/chunk-000/episode_{args.episode:06d}.parquet")
        df = pd.read_parquet(pq)
        state = np.stack(df["observation.state"].values).astype(float)
        g_left  = smooth(state[:, 6], 10)
        g_right = smooth(state[:, 13], 10)
        # SES GT
        v_gt = np.array([ds._compute_value(t, T, ep_global)[0] for t in range(T)])
        rows.append(dict(task=task, color=color, T=T, meta=meta,
                         frames=frames_np, g_left=g_left, g_right=g_right, v_gt=v_gt))

    n_rows = len(rows)
    if n_rows == 0:
        raise SystemExit("no rows to render")

    n_out_frames = int(round(args.out_fps * args.out_duration))

    fig = plt.figure(figsize=(15, 3.0 * n_rows), dpi=110)
    gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.0, 1.1, 1.1],
                          hspace=0.55, wspace=0.20)

    handles = []
    for ri, row in enumerate(rows):
        ax_v = fig.add_subplot(gs[ri, 0]); ax_v.axis("off")
        ax_g = fig.add_subplot(gs[ri, 1])
        ax_y = fig.add_subplot(gs[ri, 2])

        img = ax_v.imshow(row["frames"][0])
        ax_v.set_title(f"{row['task']}  ep {args.episode}  (T={row['T']})", fontsize=10)

        ax_g.plot(np.arange(row["T"]), row["g_left"],  color="tab:purple", lw=1.2, label="L grip")
        ax_g.plot(np.arange(row["T"]), row["g_right"], color="tab:brown",  lw=1.2, label="R grip", alpha=0.8)
        for m in row["meta"]["milestones"]:
            if m["start_frame"] > 0:
                ax_g.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
            for s, e in m["critical_windows"]:
                ax_g.axvspan(s, e, color="orange", alpha=0.18)
        ax_g.set_xlim(0, row["T"] - 1); ax_g.grid(alpha=0.3)
        ax_g.set_title(f"{row['task']}  gripper + Qwen-VL stages/cw", fontsize=8)
        ax_g.legend(loc="upper right", fontsize=6)
        ln_g = ax_g.axvline(0, color="red", lw=1.4)

        ax_y.plot(np.arange(row["T"]), row["v_gt"], color=row["color"], lw=1.6, label=f"SES GT (μ={row['v_gt'].mean():.2f})")
        for m in row["meta"]["milestones"]:
            if m["start_frame"] > 0:
                ax_y.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
            for s, e in m["critical_windows"]:
                ax_y.axvspan(s, e, color="orange", alpha=0.18)
        ax_y.set_xlim(0, row["T"] - 1); ax_y.set_ylim(-0.05, 1.10); ax_y.grid(alpha=0.3)
        ax_y.set_title(f"{row['task']}  SES GT", fontsize=8)
        ax_y.legend(loc="upper left", fontsize=7)
        if ri == n_rows - 1: ax_y.set_xlabel("frame t", fontsize=8)
        ln_y = ax_y.axvline(0, color="red", lw=1.4)
        dot_y = ax_y.plot([0], [row["v_gt"][0]], "o", color="red", ms=6, mec="white", mew=1.0)[0]
        # Stage labels above the curve
        for m in row["meta"]["milestones"]:
            ax_y.text(m["start_frame"] + 5, 1.05, m["label"][:18], fontsize=6.5, ha="left", va="top")

        handles.append(dict(img=img, T=row["T"], frames=row["frames"],
                            ln_g=ln_g, ln_y=ln_y, dot_y=dot_y, v_gt=row["v_gt"]))

    fig.suptitle(f"Qwen-VL labels — 3 tasks, ep {args.episode}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    def update(i):
        progress = i / max(n_out_frames - 1, 1)
        artists = []
        for h in handles:
            ep_frame = int(round(progress * (h["T"] - 1)))
            ep_frame = max(0, min(h["T"] - 1, ep_frame))
            h["img"].set_data(h["frames"][ep_frame])
            h["ln_g"].set_xdata([ep_frame, ep_frame])
            h["ln_y"].set_xdata([ep_frame, ep_frame])
            h["dot_y"].set_data([ep_frame], [h["v_gt"][ep_frame]])
            artists += [h["img"], h["ln_g"], h["ln_y"], h["dot_y"]]
        return artists

    anim = animation.FuncAnimation(fig, update, frames=n_out_frames,
                                   interval=1000 / args.out_fps, blit=False)
    out_path = args.out or f"{MM}/data/exps/sim-TA0509-prep-0520.0850/qwenvl_label_video_3task_ep{args.episode}.mp4"
    print(f"encoding → {out_path}")
    writer = animation.FFMpegWriter(fps=args.out_fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(out_path, writer=writer)
    print(f"saved → {out_path}")


if __name__ == "__main__":
    main()
