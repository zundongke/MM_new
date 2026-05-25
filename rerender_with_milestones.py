"""
Re-render a compare_video MP4 from a cached `.npz` (predictions + GTs) and
the source video frames, with milestone overlay applied to the value panel.

Inference is NOT re-run — this just rewrites the MP4 using the new
`render_video` (milestone bands / critical-frame markers / labels).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from visualize_two_models_video import (
    load_cam_high_frames,
    load_milestones_with_labels,
    render_video,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True,
                    help="path to a cached compare_video_*.npz produced by visualize_two_models_video.py")
    ap.add_argument("--data_path", required=True,
                    help="ALOHA dataset directory (the one we read cam_high frames from)")
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--milestones_jsonl", default=None,
                    help="optional milestones JSONL (e.g. milestones_aloha_coffee_v2.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    frame_idxs = d["frame_idxs"].tolist()
    preds_ours = d["preds_ours"]
    preds_theirs = d["preds_theirs"]
    gt_linear = d["gt_linear"]
    gt_staged = d["gt_staged"]
    ep_len = int(len(gt_linear))

    frames = load_cam_high_frames(args.data_path, args.episode)
    print(f"loaded {len(frames)} cam_high frames from {args.data_path} ep{args.episode}")

    milestones = load_milestones_with_labels(args.milestones_jsonl, args.episode)
    if milestones:
        print("milestones:")
        for s, c, lbl in milestones:
            print(f"  start={s:4d}  critical={c:4d}  label='{lbl}'")
    else:
        print(f"no milestones for ep{args.episode}")

    title = args.title or f"ALOHA ep{args.episode} | ours vs theirs (re-rendered with milestones)"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    render_video(frames=frames,
                 preds_ours=preds_ours, preds_theirs=preds_theirs,
                 gt_linear=gt_linear, gt_staged=gt_staged,
                 pred_frame_idxs=frame_idxs, ep_len=ep_len,
                 output_path=args.out, fps=args.fps, title=title,
                 milestones=milestones)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
