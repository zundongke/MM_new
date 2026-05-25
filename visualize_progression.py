"""3×3 grid: V1ms / V2md / V3fd × {MC step2500, SES step2500, SES step5000}.

Shows the saturation-fix progression on aloha-coffee ep 0:
  Row 0: original training (MC GT, multi_critical_flat) — saturated for all
  Row 1: new GT (SES, staged_equal_split) at step 2500
  Row 2: new GT (SES) at step 5000 — more training breaks remaining saturation
"""
import sys, os, argparse
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
ROOT = f"{MM}/data/exps/eval_three_versions"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def gt_curve(config_path, ep_idx, formulation=None):
    cfg = OmegaConf.load(config_path)
    vd = cfg.dataset.value_design
    vd_dict = dict(num_stages=int(vd.num_stages), ordinary_steps=int(vd.ordinary_steps),
                   critical_steps=int(vd.critical_steps), v_stage=float(vd.v_stage),
                   future_state_rule=str(vd.future_state_rule),
                   multi_critical=bool(vd.get('multi_critical', False)))
    if formulation:
        vd_dict["formulation"] = formulation
    elif "formulation" in vd:
        vd_dict["formulation"] = str(vd.formulation)
    ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                     video_width=cfg.common.video_width,
                     future_offset=int(cfg.dataset.future_offset),
                     value_design=vd_dict, milestones_jsonl=cfg.dataset.milestones_jsonl)
    ep_len = int(ds._subdataset_episode_lengths[0][ep_idx])
    cws = ds._episode_critical_windows.get(ep_idx, [])
    return np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)]), cws, ep_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EP = args.episode

    variants = [("V1ms", "milestone_fixed",            "tab:blue"),
                ("V2md", "milestone_during_critical",  "tab:green"),
                ("V3fd", "fragment_end_during_critical","tab:purple")]
    fig, axes = plt.subplots(3, 3, figsize=(18, 10), dpi=110, sharey=True)
    row_labels = ["MC step 2500\n(old GT)", "SES step 2500\n(new GT)", "SES step 5000\n(new GT, more training)"]

    for col, (name, rule, color) in enumerate(variants):
        # Get GT curves
        cfg_mc  = f"{MM}/config/train_viva-AlohaCofMC-{name}-0520.1334.yaml"
        cfg_ses = f"{MM}/config/train_viva-AlohaCofSES-{name}-0521.0958.yaml"
        gt_mc, cws, ep_len  = gt_curve(cfg_mc, EP)
        gt_ses, _, _        = gt_curve(cfg_ses, EP)

        # MC row data
        mc_path = f"{ROOT}/{name.lower()}_step2500_K10_ep{EP}.npz"
        # SES @ 2500
        ses25_path = f"{ROOT}/{name.lower()}_SES_step2500_K10_ep{EP}.npz"
        # SES @ 5000 (V1ms may not have this yet)
        ses50_path = f"{ROOT}/{name.lower()}_SES_step5000_K10_ep{EP}.npz"

        rows_data = [
            (axes[0, col], gt_mc,  mc_path,  "MC pred",   f"{name}  MC@2500"),
            (axes[1, col], gt_ses, ses25_path,"SES pred", f"{name}  SES@2500"),
            (axes[2, col], gt_ses, ses50_path,"SES pred", f"{name}  SES@5000"),
        ]
        for ax, gt, pred_path, label, title in rows_data:
            ax.plot(np.arange(ep_len), gt, "--", color="gray", lw=1.0, alpha=0.6, label="GT")
            if os.path.exists(pred_path):
                d = np.load(pred_path)
                idx, p = d["frame_idxs"], d["preds"]
                dense = np.interp(np.arange(ep_len), idx, p)
                ax.plot(np.arange(ep_len), dense, "-", color=color, lw=1.6,
                        label=f"{label} (f0={p[0]:.2f}, μ={dense.mean():.2f})")
            else:
                ax.text(0.5, 0.5, f"no data\n{os.path.basename(pred_path)}",
                        transform=ax.transAxes, ha="center", va="center", color="#aaa", fontsize=8)
            for s, e in cws: ax.axvspan(s, e, color="orange", alpha=0.12)
            ax.set_xlim(0, ep_len); ax.set_ylim(-0.05, 1.30)
            ax.set_title(title, fontsize=9)
            ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7)
    for r, lbl in enumerate(row_labels):
        axes[r, 0].set_ylabel(lbl, fontsize=10)
    axes[2, 1].set_xlabel("frame t")
    fig.suptitle(f"aloha-coffee ep {EP}  ·  saturation-fix progression  ·  3 variants × 3 configs",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = args.out or f"{ROOT}/value_progression_ep{EP}.png"
    fig.savefig(out)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
