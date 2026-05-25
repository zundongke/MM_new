"""
Video tour of the labelled-milestone dataset: concatenates several ALOHA-coffee
episodes back-to-back. Each frame shows cam_high on top and, on the bottom,
the per-episode milestone Gantt with a live cursor + a banner of the current
phase ("M1 insert capsule — ordinary", etc.). Pure dataset viz — no model.
"""

import argparse
import json
import os
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


CANONICAL = {
    "insert capsule": "M1 insert capsule",
    "insert capsule into container": "M1 insert capsule",
    "insert capsule into machine": "M1 insert capsule",
    "place cup": "M2 place cup on tray",
    "place cup on tray": "M2 place cup on tray",
    "press buttons": "M3 press buttons",
}
ORD_COLOR = {"M1 insert capsule": "#aed6f1",
             "M2 place cup on tray": "#a9dfbf",
             "M3 press buttons": "#f5cba7"}
CRIT_COLOR = {"M1 insert capsule": "#5dade2",
              "M2 place cup on tray": "#58d68d",
              "M3 press buttons": "#eb984e"}


def canon(label):
    return CANONICAL.get(label.strip().lower(), label)


def load_cam_high_frames(data_path, episode_idx):
    chunk_idx = episode_idx // 1000
    mp4 = (Path(data_path) / "videos" /
           f"chunk-{chunk_idx:03d}" /
           "observation.images.cam_high" /
           f"episode_{episode_idx:06d}.mp4")
    if not mp4.exists():
        raise FileNotFoundError(str(mp4))
    container = av.open(str(mp4))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return np.stack(frames)


def load_milestones(jsonl_path, episode_idx):
    for line in open(jsonl_path):
        row = json.loads(line)
        if int(row.get("episode_idx", -1)) != int(episode_idx):
            continue
        ms = []
        for m in sorted(row["milestones"], key=lambda x: int(x["start_frame"])):
            ms.append({"start": int(m["start_frame"]),
                       "critical": int(m["critical_frame"]),
                       "label": canon(m.get("label", ""))})
        return ms, int(row["n_frames"])
    return None, None


def classify(frame_idx, milestones, ep_len):
    """Return (phase_str, color, fg_text) for current frame."""
    for k, m in enumerate(milestones):
        next_s = milestones[k + 1]["start"] if k + 1 < len(milestones) else ep_len
        if m["start"] <= frame_idx < m["critical"]:
            return f"{m['label']} — ordinary", ORD_COLOR[m["label"]], "#1b2631"
        if m["critical"] <= frame_idx < next_s:
            return f"{m['label']} — critical", CRIT_COLOR[m["label"]], "#1b2631"
    return "(no milestone yet)", "#f4f6f7", "#7f8c8d"


def render_one_episode(frames, milestones, ep_len, ep_idx, writer, fps, fig_state):
    fig, ax_v, img_handle, ax_g, cursor, banner = fig_state
    ax_g.set_xlim(0, ep_len - 1)

    # rebuild the gantt rectangles for this episode (clear previous patches first)
    while len(ax_g.patches) > 0:
        ax_g.patches[0].remove()
    for k, m in enumerate(milestones):
        next_s = milestones[k + 1]["start"] if k + 1 < len(milestones) else ep_len
        ax_g.add_patch(patches.Rectangle((m["start"], 0),
                                         max(m["critical"] - m["start"], 0),
                                         1, facecolor=ORD_COLOR[m["label"]],
                                         edgecolor="none", zorder=1))
        ax_g.add_patch(patches.Rectangle((m["critical"], 0),
                                         max(next_s - m["critical"], 0),
                                         1, facecolor=CRIT_COLOR[m["label"]],
                                         edgecolor="none", zorder=1))

    T = min(len(frames), ep_len)
    for t in range(T):
        img_handle.set_data(frames[t])
        cursor.set_xdata([t, t])
        phase, color, _ = classify(t, milestones, ep_len)
        banner.set_text(f"ep {ep_idx}   frame {t:4d}/{ep_len}   {phase}")
        banner.set_bbox(dict(boxstyle="round,pad=0.3", facecolor=color,
                             edgecolor="#34495e", linewidth=0.5))
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.write(cv2.cvtColor(buf, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee")
    ap.add_argument("--jsonl", default="data/exps/viva-AlohaCofMS-N3T9C4-0514.0217/milestones_aloha_coffee_v2.jsonl")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 3, 10, 25])
    ap.add_argument("--out", default="data/exps/milestone_dataset_tour.mp4")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    # set up figure (constant size across episodes — only the gantt rectangles change per ep)
    sample_frames = load_cam_high_frames(args.data_path, args.episodes[0])
    h_img, w_img = sample_frames[0].shape[:2]
    fig = plt.figure(figsize=(max(w_img, 560) / 100, (h_img + h_img // 2 + 40) / 100), dpi=100)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.95, bottom=0.10)
    gs = fig.add_gridspec(2, 1, hspace=0.30, height_ratios=[2.5, 1])

    ax_v = fig.add_subplot(gs[0, 0])
    ax_v.axis("off")
    img_handle = ax_v.imshow(sample_frames[0])
    banner = ax_v.text(0.5, -0.05, "", transform=ax_v.transAxes,
                       ha="center", va="top", fontsize=10,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f6f7",
                                 edgecolor="#34495e", linewidth=0.5))

    ax_g = fig.add_subplot(gs[1, 0])
    ax_g.set_ylim(0, 1)
    ax_g.set_yticks([])
    ax_g.set_xlabel("frame index", fontsize=8)
    ax_g.tick_params(axis="x", labelsize=7)
    ax_g.set_title("milestone phases", fontsize=9)
    cursor = ax_g.axvline(0, color="#c0392b", linewidth=1.5, alpha=0.9, zorder=3)

    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open VideoWriter for {args.out}")

    fig_state = (fig, ax_v, img_handle, ax_g, cursor, banner)
    total = 0
    for ep in args.episodes:
        ms, ep_len = load_milestones(args.jsonl, ep)
        if ms is None:
            print(f"  ep {ep}: no milestone entry — skipping")
            continue
        frames = load_cam_high_frames(args.data_path, ep)
        print(f"  ep {ep}: {len(frames)} frames, {len(ms)} milestones — rendering")
        render_one_episode(frames, ms, ep_len, ep, writer, args.fps, fig_state)
        total += min(len(frames), ep_len)

    writer.release()
    plt.close(fig)
    print(f"wrote {args.out}  ({total} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
