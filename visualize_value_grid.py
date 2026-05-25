"""4-episode × 3-model grid of value curves on aloha-coffee."""
import sys, os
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


def gt_curve(config_path, ep_idx):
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
    step = (ep_len - 1) / (30 - 1)
    idxs = np.array([int(round(i * step)) for i in range(30)])
    return gt_full, idxs, gt_full[idxs], cws, ep_len


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", default="0,5,10,15,20,25,30,35,40,45,50",
                    help="comma-separated episode indices")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EPISODES = [int(x) for x in args.episodes.split(",")]
    V1 = np.load(f"{ROOT}/full_V1ms_step2500_K1.npz")
    V2 = np.load(f"{ROOT}/full_V2md_step2500_K1.npz")
    BL = np.load(f"{ROOT}/full_ViVa_step3000_K1.npz")
    n_ep = len(EPISODES)
    fig, axes = plt.subplots(n_ep, 3, figsize=(18, 2.6*n_ep), dpi=110, sharey=True)
    if n_ep == 1: axes = axes[None, :]
    cols = ["V1ms (ours)  milestone_fixed", "V2md (ours)  milestone_during_critical", "baseline ViVa  legacy linear"]
    pred_arrays = [V1["se_curves"], V2["se_curves"], BL["se_curves"]]
    colors = ["tab:blue", "tab:green", "tab:red"]

    for row, EP in enumerate(EPISODES):
        gt_full_v, idxs, gt_strided_v, cws, ep_len = gt_curve(
            "/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml", EP)
        gt_full_b, _, gt_strided_b, _, _ = gt_curve(
            "/vePFS-East/comp_robot/zundong/ViVa/config/train_full_repro.yaml", EP)
        per_model_gts_full    = [gt_full_v, gt_full_v, gt_full_b]
        per_model_gts_strided = [gt_strided_v, gt_strided_v, gt_strided_b]
        for col, ax in enumerate(axes[row]):
            pred = pred_arrays[col][EP]
            gt_full = per_model_gts_full[col]
            gt_strided = per_model_gts_strided[col]
            ax.plot(np.arange(ep_len), gt_full, "--", color="gray", lw=1.0, alpha=0.6, label="GT")
            ax.plot(idxs, gt_strided, "o", color="gray", ms=4, mfc="white", mew=1.0)
            ax.plot(idxs, pred, "-o", color=colors[col], lw=1.6, ms=4,
                    label=f"pred (μ={pred.mean():.2f})")
            if col < 2:
                for (s, e) in cws:
                    ax.axvspan(s, e, color="orange", alpha=0.12)
            mae = float(np.abs(pred - gt_strided).mean())
            mse = float(((pred - gt_strided)**2).mean())
            ax.set_title(f"ep {EP}  ·  MAE={mae:.3f}  MSE={mse:.3f}", fontsize=9)
            ax.set_ylim(-0.05, 1.25)
            ax.grid(alpha=0.3)
            if row == 0: ax.set_xlabel(""); ax.text(0.5, 1.18, cols[col], transform=ax.transAxes,
                                                     ha="center", fontsize=11, weight="bold")
            if row == n_ep - 1: ax.set_xlabel("frame index t")
            if col == 0: ax.set_ylabel(f"ep {EP}\nvalue", fontsize=10)
            ax.legend(loc="upper left", fontsize=7)
    fig.suptitle("Aloha-coffee — value prediction vs GT — V1ms / V2md / baseline ViVa", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = args.out or f"{ROOT}/value_curves_grid_n{n_ep}.png"
    fig.savefig(out)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
