"""
Gantt-style overview of the labelled-milestone dataset:
one horizontal row per ALOHA-coffee episode, milestone bands colored by phase
(ordinary = light blue, critical = amber), red vertical markers at each
critical_frame. Output: a single PNG.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


CANONICAL = {
    "insert capsule": "M1 insert capsule",
    "insert capsule into container": "M1 insert capsule",
    "insert capsule into machine": "M1 insert capsule",
    "place cup": "M2 place cup on tray",
    "place cup on tray": "M2 place cup on tray",
    "press buttons": "M3 press buttons",
}


def canonical(label: str) -> str:
    return CANONICAL.get(label.strip().lower(), label)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="data/exps/viva-AlohaCofMS-N3T9C4-0514.0217/milestones_aloha_coffee_v2.jsonl")
    ap.add_argument("--out", default="data/exps/milestone_dataset_overview.png")
    args = ap.parse_args()

    rows = []
    for line in open(args.jsonl):
        row = json.loads(line)
        rows.append(row)
    rows.sort(key=lambda r: r["episode_idx"])
    print(f"loaded {len(rows)} episodes")

    n_ep = len(rows)
    max_n = max(r["n_frames"] for r in rows)
    print(f"episodes 0..{rows[-1]['episode_idx']}, max length = {max_n}")

    fig, ax = plt.subplots(figsize=(13, max(5, 0.22 * n_ep)))
    row_h = 0.8

    # band colors per canonical milestone (M1/M2/M3) — slightly different hues so
    # rows are easy to scan across episodes.
    ord_color = {"M1 insert capsule": "#aed6f1",
                 "M2 place cup on tray": "#a9dfbf",
                 "M3 press buttons": "#f5cba7"}
    crit_color = {"M1 insert capsule": "#5dade2",
                  "M2 place cup on tray": "#58d68d",
                  "M3 press buttons": "#eb984e"}

    for i, row in enumerate(rows):
        ep = row["episode_idx"]
        ep_len = row["n_frames"]
        y = ep - row_h / 2

        # full-episode pale background bar so missing milestones are visible
        ax.add_patch(patches.Rectangle((0, y), ep_len, row_h,
                                       facecolor="#f4f6f7", edgecolor="none"))

        # pre-stage gap (frames 0..first_start) shaded white-ish (no milestone)
        ms = sorted(row["milestones"], key=lambda m: int(m["start_frame"]))
        for k, m in enumerate(ms):
            lbl = canonical(m.get("label", ""))
            s = int(m["start_frame"])
            c = int(m["critical_frame"])
            next_s = int(ms[k + 1]["start_frame"]) if k + 1 < len(ms) else ep_len
            oc = ord_color.get(lbl, "#d6dbdf")
            cc = crit_color.get(lbl, "#abb2b9")
            # ordinary band [s, c)
            ax.add_patch(patches.Rectangle((s, y), max(c - s, 0), row_h,
                                           facecolor=oc, edgecolor="none"))
            # critical band [c, next_s)
            ax.add_patch(patches.Rectangle((c, y), max(next_s - c, 0), row_h,
                                           facecolor=cc, edgecolor="none"))
            # critical_frame vertical line
            ax.plot([c, c], [y, y + row_h], color="#c0392b",
                    linewidth=0.6, alpha=0.8)

    # axes
    ax.set_xlim(0, max_n)
    ax.set_ylim(-0.5, n_ep - 0.5)
    ax.invert_yaxis()
    ax.set_xlabel("frame index", fontsize=10)
    ax.set_ylabel("episode index", fontsize=10)
    ax.set_yticks(range(n_ep))
    ax.set_yticklabels([str(r["episode_idx"]) for r in rows], fontsize=6)
    ax.tick_params(axis='x', labelsize=8)
    ax.set_title("ALOHA-coffee milestones (Qwen-VL-labelled), per-episode Gantt",
                 fontsize=11)

    # legend
    handles = []
    for k in ["M1 insert capsule", "M2 place cup on tray", "M3 press buttons"]:
        handles.append(patches.Patch(facecolor=ord_color[k],
                                     edgecolor="black", linewidth=0.3,
                                     label=f"{k} — ordinary"))
        handles.append(patches.Patch(facecolor=crit_color[k],
                                     edgecolor="black", linewidth=0.3,
                                     label=f"{k} — critical"))
    handles.append(plt.Line2D([0], [0], color="#c0392b", linewidth=1.2,
                              label="critical_frame marker"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.18),
              ncol=4, fontsize=7, frameon=False)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {Path(args.out).with_suffix('.pdf')}")

    # also dump a small per-milestone summary table
    by_lbl = defaultdict(list)
    for row in rows:
        for m in row["milestones"]:
            lbl = canonical(m.get("label", ""))
            by_lbl[lbl].append((int(m["start_frame"]), int(m["critical_frame"])))
    print("\n--- per-milestone stats (n=50) ---")
    print(f"{'milestone':<26} {'start mean':<10} {'critical mean':<13} {'ord-len mean':<13} {'crit-len mean'}")
    for lbl in ["M1 insert capsule", "M2 place cup on tray", "M3 press buttons"]:
        ents = by_lbl.get(lbl, [])
        if not ents:
            print(f"{lbl:<26} (none)")
            continue
        starts = [s for s, _ in ents]
        crits = [c for _, c in ents]
        ord_lens = [c - s for s, c in ents]
        print(f"{lbl:<26} {sum(starts)/len(starts):<10.1f} {sum(crits)/len(crits):<13.1f} "
              f"{sum(ord_lens)/len(ord_lens):<13.1f} (n={len(ents)})")


if __name__ == "__main__":
    main()
