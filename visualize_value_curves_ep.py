"""Three-panel comparison: V1ms / V2md / baseline ViVa on one aloha-coffee episode.

For one episode index, plot:
  - per-model predicted value at the 30 strided SE frames (from earlier `full_*.npz` files)
  - per-model GT value at those same 30 frames

GT formulas differ by recipe:
  V1ms / V2md (multi_critical): piecewise-linear, anchored at critical_window ends
  baseline ViVa (legacy linear): decreasing from 1.0 (frame 0) to 0.0 (last frame)
"""
import sys, os
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

ROOT = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/eval_three_versions"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def gt_curve(config_path, ep_idx, n_total):
    """Returns (gt_full, strided_indices, gt_strided)."""
    cfg = OmegaConf.load(config_path)
    if hasattr(cfg.dataset, "value_design"):
        vd = cfg.dataset.value_design
        vd_dict = dict(num_stages=int(vd.num_stages),
                       ordinary_steps=int(vd.ordinary_steps),
                       critical_steps=int(vd.critical_steps),
                       v_stage=float(vd.v_stage),
                       future_state_rule=str(vd.future_state_rule),
                       multi_critical=bool(vd.get('multi_critical', False)))
        ds = VivaDataset(data_paths=[COFFEE],
                         video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.future_offset),
                         value_design=vd_dict,
                         milestones_jsonl=cfg.dataset.milestones_jsonl)
    else:
        ds = VivaDataset(data_paths=[COFFEE],
                         video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.get('future_offset', 50)))
    ep_len = int(ds._subdataset_episode_lengths[0][ep_idx])
    cws = ds._episode_critical_windows.get(ep_idx, []) if hasattr(ds, "_episode_critical_windows") else []
    gt_full = np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)])
    # strided frames matching se_curves: n_frames=30 strided across [0, ep_len-1]
    step = (ep_len - 1) / (n_total - 1)
    idxs = np.array([int(round(i * step)) for i in range(n_total)])
    return gt_full, idxs, gt_full[idxs], cws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--output", default=f"{ROOT}/value_curves_ep{{}}.png")
    args = ap.parse_args()
    EP = args.episode
    out_path = args.output.format(EP) if "{}" in args.output else args.output

    # Load predicted curves (we have 51 episodes × 30 strided frames each)
    V1 = np.load(f"{ROOT}/full_V1ms_step2500_K1.npz")
    V2 = np.load(f"{ROOT}/full_V2md_step2500_K1.npz")
    BL = np.load(f"{ROOT}/full_ViVa_step3000_K1.npz")
    pred_V1 = V1["se_curves"][EP]          # (30,)
    pred_V2 = V2["se_curves"][EP]
    pred_BL_native = BL["se_curves"][EP]   # baseline outputs in its own (decreasing) convention

    # GT for V1ms / V2md (identical)
    gt_full_v, idxs, gt_strided_v, cws = gt_curve(
        "/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml",
        EP, n_total=30)
    ep_len = len(gt_full_v)

    # GT for baseline (legacy linear, decreasing from 1.0)
    gt_full_b, idxs_b, gt_strided_b, _ = gt_curve(
        "/vePFS-East/comp_robot/zundong/ViVa/config/train_full_repro.yaml",
        EP, n_total=30)

    # 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(20, 5), dpi=120, sharey=True)
    titles = [
        f"V1ms (ours)  ·  milestone_fixed  ·  step 2500  ·  K=1",
        f"V2md (ours)  ·  milestone_during_critical  ·  step 2500  ·  K=1",
        f"baseline ViVa  ·  legacy linear  ·  step 3000  ·  K=1",
    ]
    preds = [pred_V1, pred_V2, pred_BL_native]
    gts_full = [gt_full_v, gt_full_v, gt_full_b]
    gts_strided = [gt_strided_v, gt_strided_v, gt_strided_b]
    colors_pred = ["tab:blue", "tab:green", "tab:red"]

    for ax, title, pred, gt_full, gt_strided, color in zip(
            axes, titles, preds, gts_full, gts_strided, colors_pred):
        ax.plot(np.arange(ep_len), gt_full, "--", color="gray", lw=1.2, alpha=0.7,
                label="value GT")
        ax.plot(idxs, gt_strided, "o", color="gray", ms=5, mfc="white", mew=1.2)
        ax.plot(idxs, pred, "-o", color=color, lw=1.8, ms=5,
                label=f"prediction  (mean={pred.mean():.3f})")
        if "ours" in title or "baseline" not in title:
            for (s, e) in cws:
                ax.axvspan(s, e, color="orange", alpha=0.15)
        ax.set_xlabel("frame index t")
        ax.set_ylim(-0.05, 1.25)
        ax.axhline(0, color="gray", lw=0.4, ls=":", alpha=0.5)
        ax.axhline(1, color="gray", lw=0.4, ls=":", alpha=0.5)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    axes[0].set_ylabel("value  v ∈ [0, 1]")
    fig.suptitle(f"Aloha-coffee episode {EP}  ({ep_len} frames, {len(cws)} critical events)  —"
                 f"  per-model prediction vs GT", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"saved → {out_path}")

    # Per-model fit quality on the 30 strided frames
    print("\n=== Per-model MAE / MSE on strided frames (n=30) ===")
    print(f"  V1ms        MAE={np.abs(pred_V1 - gt_strided_v).mean():.4f}  MSE={((pred_V1 - gt_strided_v)**2).mean():.4f}")
    print(f"  V2md        MAE={np.abs(pred_V2 - gt_strided_v).mean():.4f}  MSE={((pred_V2 - gt_strided_v)**2).mean():.4f}")
    print(f"  baseline    MAE={np.abs(pred_BL_native - gt_strided_b).mean():.4f}  MSE={((pred_BL_native - gt_strided_b)**2).mean():.4f}")


if __name__ == "__main__":
    main()
