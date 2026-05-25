"""Side-by-side MC vs SES comparison for V1ms / V2md / V3fd on aloha-coffee.

For each of 3 ours-variants, plot two rows on one figure (per episode):
  Row top    : MC (old training, multi_critical_flat GT, K=10)
  Row bottom : SES (new training, staged_equal_split GT, K=10)

Both rows show GT (each model's training target) + prediction + critical_window
bands.  Annotated with frame-0 value to highlight the saturation fix.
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
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def gt_curve(config_path, ep_idx, formulation_override=None):
    cfg = OmegaConf.load(config_path)
    vd = cfg.dataset.value_design
    vd_dict = dict(num_stages=int(vd.num_stages),
                   ordinary_steps=int(vd.ordinary_steps),
                   critical_steps=int(vd.critical_steps),
                   v_stage=float(vd.v_stage),
                   future_state_rule=str(vd.future_state_rule),
                   multi_critical=bool(vd.get('multi_critical', False)))
    if formulation_override:
        vd_dict["formulation"] = formulation_override
    elif "formulation" in vd:
        vd_dict["formulation"] = str(vd.formulation)
    ds = VivaDataset(
        data_paths=[COFFEE], video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.future_offset),
        value_design=vd_dict,
        milestones_jsonl=cfg.dataset.milestones_jsonl,
    )
    ep_len = int(ds._subdataset_episode_lengths[0][ep_idx])
    cws = ds._episode_critical_windows.get(ep_idx, [])
    gt_full = np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)])
    return gt_full, cws, ep_len


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    EP = args.episode

    variants = [
        ("V1ms", "milestone_fixed",            "tab:blue"),
        ("V2md", "milestone_during_critical",  "tab:green"),
        ("V3fd", "fragment_end_during_critical","tab:purple"),
    ]
    root = f"{MM}/data/exps/eval_three_versions"

    fig, axes = plt.subplots(2, 3, figsize=(18, 7), dpi=110, sharey=True)
    for col, (name, rule, color) in enumerate(variants):
        # MC row
        mc_npz = f"{root}/{name.lower()}_step2500_K10_ep{EP}.npz" if name == "V1ms" else None
        if mc_npz and os.path.exists(mc_npz):
            mc = np.load(mc_npz)
            mc_idx = mc["frame_idxs"]
            mc_pred = mc["preds"]
        else:
            mc_idx, mc_pred = None, None

        # SES row
        ses = np.load(f"{root}/{name.lower()}_SES_step2500_K10_ep{EP}.npz")
        ses_idx, ses_pred = ses["frame_idxs"], ses["preds"]

        # GT curves
        mc_config = f"{MM}/config/train_viva-AlohaCofMC-{name}-0520.1334.yaml"
        ses_config = f"{MM}/config/train_viva-AlohaCofSES-{name}-0521.0958.yaml"
        gt_mc, cws, ep_len  = gt_curve(mc_config, EP)
        gt_ses, _, _        = gt_curve(ses_config, EP)

        # Top row: MC
        ax = axes[0, col]
        if mc_idx is not None:
            ax.plot(np.arange(ep_len), gt_mc, "--", color="gray", lw=1.0, alpha=0.6, label="MC GT (overshoots 1)")
            dense_mc = np.interp(np.arange(ep_len), mc_idx, mc_pred)
            ax.plot(np.arange(ep_len), dense_mc, "-", color=color, lw=1.6,
                    label=f"MC pred (μ={dense_mc.mean():.2f}, f0={mc_pred[0]:.2f})")
        else:
            ax.text(0.5, 0.5, f"no MC K=10 data for {name}",
                    transform=ax.transAxes, ha="center", color="#888")
        for s, e in cws: ax.axvspan(s, e, color="orange", alpha=0.12)
        ax.set_xlim(0, ep_len); ax.set_ylim(-0.05, 1.30)
        ax.set_title(f"{name}  ·  MC (old GT)  ·  step 2500  ·  K=10", fontsize=10)
        ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7)

        # Bottom row: SES
        ax = axes[1, col]
        ax.plot(np.arange(ep_len), gt_ses, "--", color="gray", lw=1.0, alpha=0.6, label="SES GT (bounded by 1)")
        dense_ses = np.interp(np.arange(ep_len), ses_idx, ses_pred)
        ax.plot(np.arange(ep_len), dense_ses, "-", color=color, lw=1.6,
                label=f"SES pred (μ={dense_ses.mean():.2f}, f0={ses_pred[0]:.2f})")
        for s, e in cws: ax.axvspan(s, e, color="orange", alpha=0.12)
        ax.set_xlim(0, ep_len); ax.set_ylim(-0.05, 1.30)
        ax.set_xlabel("frame t")
        ax.set_title(f"{name}  ·  SES (new GT)  ·  step 2500  ·  K=10", fontsize=10)
        ax.grid(alpha=0.3); ax.legend(loc="upper left", fontsize=7)

    axes[0, 0].set_ylabel("value (MC GT)")
    axes[1, 0].set_ylabel("value (SES GT)")
    fig.suptitle(f"aloha-coffee episode {EP}  ·  MC (top) vs SES (bottom) — three ours variants",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = args.out or f"{root}/value_ses_vs_mc_ep{EP}.png"
    fig.savefig(out)
    print(f"saved → {out}")


if __name__ == "__main__":
    main()
