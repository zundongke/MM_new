"""N-episode × 4-model grid (V1ms / V2md / V3fd / baseline) for aloha-coffee."""
import sys, os, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

ROOT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/eval_three_versions"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def gt_curve(config_path, ep_idx, n=30):
    cfg = OmegaConf.load(config_path)
    if hasattr(cfg.dataset, "value_design"):
        vd = cfg.dataset.value_design
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.future_offset),
                         value_design=dict(num_stages=int(vd.num_stages),
                                           ordinary_steps=int(vd.ordinary_steps),
                                           critical_steps=int(vd.critical_steps),
                                           v_stage=float(vd.v_stage),
                                           future_state_rule=str(vd.future_state_rule),
                                           multi_critical=bool(vd.get('multi_critical', False))),
                         milestones_jsonl=cfg.dataset.milestones_jsonl)
    else:
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.get('future_offset', 50)))
    ep_len = int(ds._subdataset_episode_lengths[0][ep_idx])
    cws = ds._episode_critical_windows.get(ep_idx, []) if hasattr(ds, "_episode_critical_windows") else []
    gt_full = np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)])
    step = (ep_len - 1) / (n - 1)
    idxs = np.array([int(round(i * step)) for i in range(n)])
    return gt_full, idxs, gt_full[idxs], cws, ep_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="0,5,10,15,20,25,30,35,40,45")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EPISODES = [int(x) for x in args.episodes.split(",")]
    n_ep = len(EPISODES)

    V1 = np.load(f"{ROOT}/full_V1ms_step2500_K1.npz")["se_curves"]
    V2 = np.load(f"{ROOT}/full_V2md_step2500_K1.npz")["se_curves"]
    V3 = np.load(f"{ROOT}/full_V3fd_step2500_K1.npz")["se_curves"]
    BL = np.load(f"{ROOT}/full_ViVa_step3000_K1.npz")["se_curves"]
    pred_arrays = [V1, V2, V3, BL]
    cols = ["V1ms (ours)\nmilestone_fixed",
            "V2md (ours)\nmilestone_during_critical",
            "V3fd (ours)\nfragment_end_during_critical",
            "baseline ViVa\nlegacy linear"]
    colors = ["tab:blue", "tab:green", "tab:purple", "tab:red"]
    cfg_ours = "/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml"
    cfg_baseline = "/vePFS-East/comp_robot/zundong/ViVa/config/train_full_repro.yaml"

    fig, axes = plt.subplots(n_ep, 4, figsize=(22, 2.6 * n_ep), dpi=110, sharey=True)
    if n_ep == 1: axes = axes[None, :]
    for row, EP in enumerate(EPISODES):
        gt_full_v, idxs, gt_str_v, cws, ep_len = gt_curve(cfg_ours, EP)
        gt_full_b, _, gt_str_b, _, _ = gt_curve(cfg_baseline, EP)
        gts_full = [gt_full_v, gt_full_v, gt_full_v, gt_full_b]
        gts_str  = [gt_str_v,  gt_str_v,  gt_str_v,  gt_str_b]
        for col, ax in enumerate(axes[row]):
            pred = pred_arrays[col][EP]
            ax.plot(np.arange(ep_len), gts_full[col], "--", color="gray", lw=1.0, alpha=0.6, label="GT")
            ax.plot(idxs, gts_str[col], "o", color="gray", ms=4, mfc="white", mew=1.0)
            ax.plot(idxs, pred, "-o", color=colors[col], lw=1.6, ms=4,
                    label=f"pred (μ={pred.mean():.2f})")
            if col < 3:
                for (s, e) in cws:
                    ax.axvspan(s, e, color="orange", alpha=0.12)
            mae = float(np.abs(pred - gts_str[col]).mean())
            mse = float(((pred - gts_str[col])**2).mean())
            ax.set_title(f"ep {EP}  MAE={mae:.3f}  MSE={mse:.3f}", fontsize=9)
            ax.set_ylim(-0.05, 1.25); ax.grid(alpha=0.3)
            if row == 0:
                ax.text(0.5, 1.20, cols[col], transform=ax.transAxes,
                        ha="center", fontsize=10, weight="bold")
            if row == n_ep - 1: ax.set_xlabel("frame index t")
            if col == 0: ax.set_ylabel(f"ep {EP}\nvalue", fontsize=10)
            ax.legend(loc="upper left", fontsize=7)
    fig.suptitle("Aloha-coffee — value prediction vs GT — V1ms / V2md / V3fd (ours) + baseline ViVa  (step-2500 ours, step-3000 baseline, K=1)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = args.out or f"{ROOT}/value_curves_grid4_n{n_ep}.png"
    fig.savefig(out)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
