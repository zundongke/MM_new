"""
Plot per-frame adjacency for one ALOHA-coffee episode.
Each frame belongs to exactly one stage; adjacency is computed against that
stage's own milestone (= stage_end - 1). Three peaks per episode.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_episode_milestones(jsonl, ep):
    for line in open(jsonl):
        row = json.loads(line)
        if int(row["episode_idx"]) == int(ep):
            ms = sorted(row["milestones"], key=lambda m: int(m["start_frame"]))
            pairs = [(int(m["start_frame"]), int(m["critical_frame"]),
                      m.get("label", f"stage")) for m in ms]
            # Force first stage to start at frame 0 (matches viva_dataset.py)
            if pairs and pairs[0][0] != 0:
                pairs[0] = (0, pairs[0][1], pairs[0][2])
            return pairs, int(row["n_frames"])
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="data/exps/viva-AlohaCofMS-N3T9C4-0514.0217/milestones_aloha_coffee_v2.jsonl")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", default="data/exps/adjacency_ep0.png")
    args = ap.parse_args()

    pairs, ep_len = load_episode_milestones(args.jsonl, args.episode)
    if pairs is None:
        raise SystemExit(f"no milestones for ep{args.episode}")

    # adjacency per frame (assigned to the stage the frame is in)
    adj = np.zeros(ep_len, dtype=np.float32)
    stage_of = np.full(ep_len, -1, dtype=np.int32)
    for i, (s, c, _) in enumerate(pairs):
        next_s = pairs[i + 1][0] if i + 1 < len(pairs) else ep_len
        stage_end = next_s
        milestone_frame = max(stage_end - 1, 0)
        stage_length = max(stage_end - s, 1)
        for f in range(s, next_s):
            adj[f] = max(0.0, 1.0 - abs(f - milestone_frame) / stage_length)
            stage_of[f] = i

    fig, ax = plt.subplots(figsize=(12, 4.2))
    stage_colors = ["#5dade2", "#58d68d", "#eb984e"]
    ord_colors   = ["#aed6f1", "#a9dfbf", "#f5cba7"]

    # phase bands behind
    for i, (s, c, lbl) in enumerate(pairs):
        next_s = pairs[i + 1][0] if i + 1 < len(pairs) else ep_len
        ax.axvspan(s, c, ymin=0, ymax=1, color=ord_colors[i % 3], alpha=0.35, zorder=0)
        ax.axvspan(c, next_s, ymin=0, ymax=1, color=stage_colors[i % 3], alpha=0.35, zorder=0)
        # critical-frame line
        ax.axvline(c, color="#c0392b", linewidth=0.8, alpha=0.7, zorder=1)
        # milestone-frame line (= stage_end - 1)
        ax.axvline(max(next_s - 1, 0), color="#1b2631", linewidth=1.0,
                   linestyle="--", alpha=0.7, zorder=1)
        ax.text((s + c) / 2, 1.04, f"M{i+1}: {lbl}",
                ha="center", va="bottom", fontsize=8, color="#1b2631")

    # adjacency curve, per-stage colored
    xs = np.arange(ep_len)
    for i in range(len(pairs)):
        mask = stage_of == i
        ax.plot(xs[mask], adj[mask], color=stage_colors[i % 3],
                linewidth=1.6, zorder=3, label=f"M{i+1} adjacency")

    ax.set_xlim(0, ep_len - 1)
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("frame index", fontsize=10)
    ax.set_ylabel("adjacency", fontsize=10)
    ax.set_title(f"per-frame adjacency — ALOHA coffee ep {args.episode}  "
                 f"(triangular, peak at milestone_frame = stage_end−1)",
                 fontsize=10)
    ax.grid(True, alpha=0.3)

    legend_handles = [
        mpatches.Patch(color="#aed6f1", alpha=0.55, label="ordinary band"),
        mpatches.Patch(color="#5dade2", alpha=0.55, label="critical band"),
        plt.Line2D([0], [0], color="#c0392b", lw=0.9, label="critical_frame"),
        plt.Line2D([0], [0], color="#1b2631", lw=1.0, ls="--", label="milestone_frame (= stage_end−1)"),
        plt.Line2D([0], [0], color="#5dade2", lw=1.6, label="adjacency"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    fig.savefig(Path(args.out).with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {Path(args.out).with_suffix('.pdf')}")

    # quick sanity print
    print("\n--- adjacency at notable frames ---")
    for i, (s, c, lbl) in enumerate(pairs):
        next_s = pairs[i + 1][0] if i + 1 < len(pairs) else ep_len
        mf = max(next_s - 1, 0)
        print(f"  M{i+1} {lbl:<22}  start={s:4d} (adj={adj[s]:.3f})  "
              f"crit={c:4d} (adj={adj[c]:.3f})  milestone={mf:4d} (adj={adj[mf]:.3f})")


if __name__ == "__main__":
    main()
