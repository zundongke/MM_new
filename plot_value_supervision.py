"""
Plot per-frame value supervision (GT) for one ALOHA-coffee episode.

Two curves:
  - GT_staged  — the staged supervision the VALUE head is trained on
                 (Mode 1 of viva_dataset._compute_value: V-time per ordinary
                  step, V-sim per critical step, climbing from 0 to ~N·V_stage).
  - GT_linear  — the legacy sliding value-to-go (ep_len-1-f)/(ep_len-1),
                 included for reference.

Plus the now-familiar milestone bands and the dashed milestone_frame lines.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viva_dataset import VivaDataset, compute_dataset_state_stats
from visualize_two_models_video import load_milestones_with_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train_repro_coffee_ms5a.yaml",
                    help="any config that points at the milestones JSONL and value_design")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", default="data/exps/value_supervision_ep0.png")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    data_path = str(list(cfg.dataset.data_paths)[0])
    state_stats = compute_dataset_state_stats([data_path])
    vd = cfg.dataset.get("value_design", {})
    value_design = {
        "num_stages": int(vd.get("num_stages", 1)),
        "ordinary_steps": int(vd.get("ordinary_steps", 1)),
        "critical_steps": int(vd.get("critical_steps", 1)),
        "v_stage": float(vd.get("v_stage", 1.0)),
        # leave future_state_rule out: doesn't affect _compute_value (only the
        # future_state head's target frame, not the value-head target).
    }
    milestones_jsonl = str(cfg.dataset.milestones_jsonl)

    ds = VivaDataset(
        data_paths=[data_path],
        video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        state_stats=state_stats,
        future_offset=int(getattr(cfg.dataset, "future_offset", 50)),
        value_design=value_design,
        milestones_jsonl=milestones_jsonl,
    )
    ep_len = ds._subdataset_episode_lengths[0][args.episode]
    print(f"ep {args.episode} length = {ep_len}")

    gt_staged = np.zeros(ep_len, dtype=np.float32)
    is_critical = np.zeros(ep_len, dtype=bool)
    for f in range(ep_len):
        v, ic = ds._compute_value(int(f), int(ep_len), episode_idx=int(args.episode))
        gt_staged[f] = float(v)
        is_critical[f] = bool(ic)
    gt_linear = (ep_len - 1 - np.arange(ep_len)) / max(ep_len - 1, 1)

    # cap of staged supervision = N * V_stage (with [0,1] head this is clamped/displayed as <=1)
    N = value_design["num_stages"]
    Vstage = value_design["v_stage"]
    cap = N * Vstage
    print(f"value_design: N={N}, T1={value_design['ordinary_steps']}, "
          f"T2={value_design['critical_steps']}, V_stage={Vstage}, total cap = N·V_stage = {cap}")
    print(f"gt_staged range: [{gt_staged.min():.3f}, {gt_staged.max():.3f}]   "
          f"(should sweep 0 → {cap})")

    # milestone bands
    milestones = load_milestones_with_labels(milestones_jsonl, args.episode)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ord_colors  = ["#aed6f1", "#a9dfbf", "#f5cba7"]
    crit_colors = ["#5dade2", "#58d68d", "#eb984e"]

    if milestones:
        for i, (s, c, lbl) in enumerate(milestones):
            next_s = milestones[i + 1][0] if i + 1 < len(milestones) else ep_len
            ax.axvspan(s, c, ymin=0, ymax=1, color=ord_colors[i % 3],
                       alpha=0.35, zorder=0)
            ax.axvspan(c, next_s, ymin=0, ymax=1, color=crit_colors[i % 3],
                       alpha=0.35, zorder=0)
            ax.axvline(c, color="#c0392b", linewidth=0.8, alpha=0.7, zorder=1)
            ax.axvline(max(next_s - 1, 0), color="#1b2631", linewidth=1.0,
                       linestyle="--", alpha=0.7, zorder=1)
            ax.text((s + c) / 2, max(cap, 1.0) * 1.04, f"M{i+1}: {lbl}",
                    ha="center", va="bottom", fontsize=8, color="#1b2631")

    xs = np.arange(ep_len)
    ax.plot(xs, gt_staged, color="#2a4a76", linewidth=1.6,
            label="GT_staged (value-head supervision)")
    ax.plot(xs, gt_linear, color="#27ae60", linewidth=1.2, linestyle="--",
            alpha=0.85, label="GT_linear (legacy sliding value-to-go)")

    # mark critical-vs-ordinary on the staged curve with a thin marker overlay
    ax.scatter(xs[is_critical], gt_staged[is_critical], s=4, color="#c0392b",
               alpha=0.65, zorder=4, label="critical-phase frames")

    ax.set_xlim(0, ep_len - 1)
    ax.set_ylim(-0.05, max(cap, 1.05) + 0.10)
    ax.set_xlabel("frame index", fontsize=10)
    ax.set_ylabel("value", fontsize=10)
    ax.set_title(f"per-frame value supervision — ALOHA coffee ep {args.episode}  "
                 f"(N={N}, T1={value_design['ordinary_steps']}, "
                 f"T2={value_design['critical_steps']}, V_stage={Vstage})",
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    fig.savefig(Path(args.out).with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {args.out}")
    print(f"wrote {Path(args.out).with_suffix('.pdf')}")

    print("\n--- gt_staged at notable frames ---")
    if milestones:
        for i, (s, c, lbl) in enumerate(milestones):
            next_s = milestones[i + 1][0] if i + 1 < len(milestones) else ep_len
            mf = max(next_s - 1, 0)
            print(f"  M{i+1} {lbl:<22}  "
                  f"start={s:4d} v={gt_staged[s]:.3f}   "
                  f"crit={c:4d} v={gt_staged[c]:.3f}   "
                  f"milestone={mf:4d} v={gt_staged[mf]:.3f}")


if __name__ == "__main__":
    main()
