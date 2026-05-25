"""Show the self-derived milestone labels on aloha towel/candy/coffee.

For sample episodes of each task, plot:
  - top: smoothed gripper signals (state[6] left, state[13] right)
  - bottom: SES GT value curve, with stage starts + critical_windows overlaid
"""
import sys, os, json, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

ROOT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/sim-TA0509-prep-0520.0850"
MERGED = f"{ROOT}/milestones_3task_merged.jsonl"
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
    ap.add_argument("--eps_per_task", type=int, default=3)
    ap.add_argument("--out", default=f"{ROOT}/self_labels_overview.png")
    args = ap.parse_args()

    # Map episode_idx -> milestone row
    by_ep = {}
    for line in open(MERGED):
        d = json.loads(line)
        by_ep[d["episode_idx"]] = d

    # Set up VivaDataset to evaluate the SES GT curve for any (ep_idx, frame)
    cfg = OmegaConf.load("/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofSES-3task-SMOKE.yaml")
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
        milestones_jsonl=cfg.dataset.milestones_jsonl,
        subdataset_ep_offsets=[0, 100, 200],
    )

    # Pick 3 episodes spread across [0, 25, 49] per task (evenly)
    sample_locs = [0, 25, 49][:args.eps_per_task]
    n_rows = len(TASKS) * args.eps_per_task
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 2.6*n_rows), dpi=110,
                              gridspec_kw=dict(width_ratios=[1.0, 1.0], wspace=0.18))

    for ti, (task_name, lerobot_name, offset, color) in enumerate(TASKS):
        # episode parquet dir
        pq_dir = f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}/data/chunk-000"
        for ei, local_ep in enumerate(sample_locs):
            row = ti * args.eps_per_task + ei
            ep_idx = offset + local_ep
            milestones = by_ep[ep_idx]["milestones"]
            T = by_ep[ep_idx]["n_frames"]

            df = pd.read_parquet(f"{pq_dir}/episode_{local_ep:06d}.parquet")
            state = np.stack(df["observation.state"].values).astype(float)
            g_left  = smooth(state[:, 6], 10)
            g_right = smooth(state[:, 13], 10)

            # gripper plot
            ax = axes[row, 0]
            ax.plot(np.arange(T), g_left,  color="tab:purple", lw=1.4, label="state[6] (L gripper)")
            ax.plot(np.arange(T), g_right, color="tab:brown",  lw=1.4, label="state[13] (R gripper)", alpha=0.8)
            for m in milestones:
                if m["start_frame"] > 0:
                    ax.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
                for s, e in m["critical_windows"]:
                    ax.axvspan(s, e, color="orange", alpha=0.15)
            ax.set_xlim(0, T-1)
            ax.set_title(f"{task_name}  ep {local_ep}  (T={T})  —  gripper signals + cut frames",
                         fontsize=9)
            ax.set_ylabel("gripper", fontsize=9)
            ax.legend(loc="upper right", fontsize=7); ax.grid(alpha=0.3)

            # SES GT plot
            v_curve = np.array([ds._compute_value(t, T, ep_idx)[0] for t in range(T)])
            ax = axes[row, 1]
            ax.plot(np.arange(T), v_curve, color=color, lw=1.8, label="SES GT")
            for m in milestones:
                if m["start_frame"] > 0:
                    ax.axvline(m["start_frame"], color="red", lw=1.0, ls="--")
                for s, e in m["critical_windows"]:
                    ax.axvspan(s, e, color="orange", alpha=0.15)
            ax.axhline(1.0, color="gray", lw=0.5, ls=":")
            ax.set_xlim(0, T-1); ax.set_ylim(-0.05, 1.10)
            cuts = [m["start_frame"] for m in milestones[1:]]
            ax.set_title(f"{task_name}  ep {local_ep}  —  SES GT  (cuts={cuts})", fontsize=9)
            ax.set_ylabel("v_GT", fontsize=9); ax.grid(alpha=0.3)

    for ax_row in axes:
        ax_row[0].set_xlabel("frame t" if ax_row is axes[-1] else "")
        ax_row[1].set_xlabel("frame t" if ax_row is axes[-1] else "")
    fig.suptitle("Self-derived milestone labels — gripper signal vs SES GT  (3 tasks × 3 episodes)",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(args.out)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
