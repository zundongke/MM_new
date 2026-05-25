"""Demonstrate the user's proposed value GT formulation.

Each stage owns 1/N of [0, 1].  Within a stage, the bottom half (1/(2N)) is
the ordinary phase; the top half (1/(2N)) is split equally across the K
critical events of that stage.  The value can never exceed 1.

Compared against the current multi_critical formula on aloha-coffee episodes.
"""
import os, sys, json, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"
JSONL = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/sim-TA0509-prep-0520.0850/milestones_aloha_coffee_multicrit.jsonl"
OUT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/eval_three_versions/value_gt_v2_compare.png"


def clip(x, lo, hi): return max(lo, min(hi, x))


def value_gt_v2(t, N, milestones, ep_len):
    """User's proposed staged-equal-split formulation.  Returns v ∈ [0, 1]."""
    # 1. find which stage frame t belongs to (by start_frame intervals)
    stage_idx0 = 0
    for k in range(N):
        if t >= milestones[k]["start_frame"]:
            stage_idx0 = k
        else:
            break
    i = stage_idx0 + 1
    stage = milestones[stage_idx0]
    stage_start = stage["start_frame"]
    stage_end = milestones[stage_idx0 + 1]["start_frame"] if stage_idx0 + 1 < N else ep_len
    stage_base = (i - 1) / N

    cws = sorted(stage["critical_windows"], key=lambda x: x[1])
    K = len(cws)
    if K == 0:
        f = clip((t - stage_start) / max(stage_end - stage_start, 1), 0.0, 1.0)
        return min(stage_base + (1.0 / N) * f, 1.0)

    ord_end = cws[0][0]                          # start of first critical window
    cw_ends = [cw[1] - 1 for cw in cws]

    if t <= stage_start:
        return stage_base
    if t < ord_end:
        # ordinary phase: stage_base → stage_base + 1/(2N)
        f = clip((t - stage_start) / max(ord_end - stage_start, 1), 0.0, 1.0)
        return min(stage_base + (1.0 / (2 * N)) * f, 1.0)

    completed = sum(1 for ee in cw_ends if ee <= t)
    if completed >= K:
        return min(i / N, 1.0)              # held at top of stage until next stage_start

    # in critical phase, interpolating between consecutive event-end anchors
    if completed == 0:
        prev_anchor, v_prev = ord_end,           stage_base + 1.0 / (2 * N)
        next_anchor, v_next = cw_ends[0],        stage_base + 1.0 / (2 * N) + 1.0 / (2 * N * K)
    else:
        prev_anchor = cw_ends[completed - 1]
        next_anchor = cw_ends[completed]
        v_prev = stage_base + 1.0 / (2 * N) + completed       * (1.0 / (2 * N * K))
        v_next = stage_base + 1.0 / (2 * N) + (completed + 1) * (1.0 / (2 * N * K))
    span = max(next_anchor - prev_anchor, 1)
    f = clip((t - prev_anchor) / span, 0.0, 1.0)
    return min(v_prev + f * (v_next - v_prev), 1.0)


def value_gt_current(t, N_unused, milestones, ep_len):
    """Current multi_critical formula, for comparison."""
    # flatten cws across milestones (matches viva_dataset.py loader)
    all_cws = []
    for m in milestones:
        for cw in m.get("critical_windows", []):
            all_cws.append(tuple(cw))
    M = len(all_cws)
    event_ends = sorted([ce - 1 for _, ce in all_cws])
    completed = sum(1 for ee in event_ends if ee <= t)
    prev_anchor = event_ends[completed - 1] if completed > 0 else 0
    next_anchor = event_ends[completed]     if completed < M else (ep_len - 1)
    span = max(next_anchor - prev_anchor, 1)
    progress = clip((t - prev_anchor) / span, 0.0, 1.0)
    return (completed + progress) / M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="0,1,10,25")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    EPISODES = [int(x) for x in args.episodes.split(",")]

    # Load JSONL
    by_ep = {}
    with open(JSONL) as f:
        for line in f:
            d = json.loads(line)
            by_ep[d["episode_idx"]] = d
    print(f"loaded {len(by_ep)} episode milestone entries")

    # Need ep_len: use lerobot dataset to find it
    cfg = OmegaConf.load("/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml")
    ds = VivaDataset(
        data_paths=[COFFEE],
        video_height=cfg.common.video_height, video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.future_offset),
    )

    fig, axes = plt.subplots(len(EPISODES), 1, figsize=(11, 3.2 * len(EPISODES)), dpi=110)
    if len(EPISODES) == 1: axes = [axes]
    for ax, EP in zip(axes, EPISODES):
        if EP not in by_ep:
            ax.text(0.5, 0.5, f"ep {EP} not in JSONL", transform=ax.transAxes,
                    ha="center"); continue
        entry = by_ep[EP]
        ep_len = int(ds._subdataset_episode_lengths[0][EP])
        milestones = entry["milestones"]
        N = len(milestones)

        v_new = np.array([value_gt_v2(t, N, milestones, ep_len) for t in range(ep_len)])
        v_old = np.array([value_gt_current(t, N, milestones, ep_len) for t in range(ep_len)])

        ax.plot(np.arange(ep_len), v_old, "--", color="tab:red", lw=1.3, label="current (multi_critical) — can exceed 1.0")
        ax.plot(np.arange(ep_len), v_new, "-",  color="tab:blue", lw=1.8,
                label="proposed (stage-equal-split) — capped at 1.0")
        for m in milestones:
            for s, e in m.get("critical_windows", []):
                ax.axvspan(s, e, color="orange", alpha=0.18)
            ax.axvline(m["start_frame"], color="gray", lw=0.5, ls=":", alpha=0.6)
        ax.axhline(1.0, color="red", lw=0.5, ls=":", alpha=0.5)
        ax.set_xlim(0, ep_len); ax.set_ylim(-0.05, 1.30)
        ax.set_title(f"episode {EP}  (n_frames={ep_len}, N={N} stages, "
                     f"M={sum(len(m['critical_windows']) for m in milestones)} critical events total)",
                     fontsize=10)
        ax.set_xlabel("frame t"); ax.set_ylabel("value GT")
        ax.legend(loc="lower right", fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("Aloha-coffee value GT — proposed vs current formula", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
