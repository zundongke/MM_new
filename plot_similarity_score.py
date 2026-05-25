"""
Per-frame similarity score for one ALOHA-coffee episode.

For each frame f:
    img   = milestone_image of the stage f belongs to (cam_high at stage_end-1)
    state = current-frame proprio state (dataset-normalized, [-1,1])
    sim   = SimilarityModule.similarity(img, state) ∈ [-1, 1]

Plot: per-frame sim curve, GT training target (1.0 in ordinary phase,
adjacency in critical phase), raw adjacency for reference, milestone bands.
Runs on CPU — sim module is tiny (~3.5 MB ckpt).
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
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from viva_dataset import VivaDataset, compute_dataset_state_stats
from similarity_model import SimilarityModule
from visualize_two_models_video import load_milestones_with_labels


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim_ckpt", default="data/exps/sim-AlohaCofMSv2-N3T9C4-0518.0618/checkpoints/sim_final.pt")
    ap.add_argument("--config", default="config/train_similarity_aloha_coffee_v2.yaml",
                    help="config that points at the dataset + milestones + value_design")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--out", default="data/exps/similarity_score_ep0.png")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    data_path = str(list(cfg.dataset.data_paths)[0])

    # state stats: compute from data (consistent with sim training)
    state_stats = compute_dataset_state_stats([data_path])

    vd = cfg.dataset.get("value_design", {})
    value_design = {
        "num_stages": int(vd.get("num_stages", 1)),
        "ordinary_steps": int(vd.get("ordinary_steps", 1)),
        "critical_steps": int(vd.get("critical_steps", 1)),
        "v_stage": float(vd.get("v_stage", 1.0)),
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
        num_neg_states=0,            # don't need negatives just to read sim
    )
    ep_lens = ds._subdataset_episode_lengths[0]
    ep_len = ep_lens[args.episode]
    global_start = sum(ep_lens[:args.episode])
    print(f"ep {args.episode} length = {ep_len}")

    # ---- load sim module ----
    ckpt = torch.load(args.sim_ckpt, map_location=args.device, weights_only=False)
    sim_module = SimilarityModule(
        embed_dim=int(cfg.training.embed_dim),
        state_dim=int(getattr(cfg.training, "state_dim", 14)),
        base_ch=int(getattr(cfg.training, "base_ch", 32)),
        neg_margin=float(getattr(cfg.training, "neg_margin", 0.3)),
        image_encoder_kind=str(getattr(cfg.training, "image_encoder_kind", "cnn")),
        resnet_name=str(getattr(cfg.training, "resnet_name", "resnet18")),
        resnet_pretrained=bool(getattr(cfg.training, "resnet_pretrained", True)),
    ).to(args.device)
    sim_module.load_state_dict(ckpt["model"])
    sim_module.eval()
    print(f"loaded sim ckpt step={ckpt.get('step','?')}, "
          f"{sum(p.numel() for p in sim_module.parameters())/1e6:.2f}M params")

    # ---- per-frame inference ----
    sim_scores = np.zeros(ep_len, dtype=np.float32)
    is_critical = np.zeros(ep_len, dtype=bool)
    cursor = 0
    while cursor < ep_len:
        batch_indices = list(range(cursor, min(cursor + args.batch_size, ep_len)))
        samples = [ds[global_start + f] for f in batch_indices]
        imgs = torch.stack([s["milestone_image"] for s in samples]).to(args.device, dtype=torch.float32)
        sts = torch.stack([s["state"] for s in samples]).to(args.device, dtype=torch.float32)
        scores = sim_module.similarity(imgs, sts).cpu().numpy()
        for j, f in enumerate(batch_indices):
            sim_scores[f] = scores[j]
            is_critical[f] = bool(samples[j].get("is_critical", False))
        cursor += len(batch_indices)
        if cursor % (args.batch_size * 4) == 0 or cursor >= ep_len:
            print(f"  inferred {cursor}/{ep_len}")

    # ---- targets to overlay ----
    milestones = load_milestones_with_labels(milestones_jsonl, args.episode)
    # force first stage to start at frame 0 (matches viva_dataset)
    if milestones and milestones[0][0] != 0:
        milestones = [(0, milestones[0][1], milestones[0][2])] + milestones[1:]

    adjacency = np.zeros(ep_len, dtype=np.float32)
    stage_of = np.full(ep_len, -1, dtype=np.int32)
    crit_of = np.zeros(ep_len, dtype=bool)
    for i, (s, c, _) in enumerate(milestones):
        next_s = milestones[i + 1][0] if i + 1 < len(milestones) else ep_len
        stage_end = next_s
        milestone_frame = max(stage_end - 1, 0)
        stage_length = max(stage_end - s, 1)
        for f in range(s, next_s):
            adjacency[f] = max(0.0, 1.0 - abs(f - milestone_frame) / stage_length)
            stage_of[f] = i
            if f >= c:
                crit_of[f] = True
    target = np.where(crit_of, adjacency, 1.0).astype(np.float32)

    # ---- plot ----
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ord_colors  = ["#aed6f1", "#a9dfbf", "#f5cba7"]
    crit_colors = ["#5dade2", "#58d68d", "#eb984e"]

    if milestones:
        for i, (s, c, lbl) in enumerate(milestones):
            next_s = milestones[i + 1][0] if i + 1 < len(milestones) else ep_len
            ax.axvspan(s, c, ymin=0, ymax=1, color=ord_colors[i % 3], alpha=0.30, zorder=0)
            ax.axvspan(c, next_s, ymin=0, ymax=1, color=crit_colors[i % 3], alpha=0.30, zorder=0)
            ax.axvline(c, color="#c0392b", linewidth=0.8, alpha=0.7, zorder=1)
            ax.axvline(max(next_s - 1, 0), color="#1b2631", linewidth=1.0, linestyle="--", alpha=0.7, zorder=1)
            ax.text((s + c) / 2, 1.06, f"M{i+1}: {lbl}", ha="center", va="bottom",
                    fontsize=8, color="#1b2631")

    xs = np.arange(ep_len)
    ax.plot(xs, sim_scores, color="#1b2631", linewidth=1.6,
            label="ŷ sim (model output)")
    ax.plot(xs, target, color="#c0392b", linewidth=1.2,
            label="GT target (1.0 in ord, adjacency in crit)")
    ax.plot(xs, adjacency, color="#7f8c8d", linewidth=0.9, linestyle=":",
            alpha=0.85, label="adjacency (reference, training ignores in ord)")

    ax.set_xlim(0, ep_len - 1)
    ax.set_ylim(-0.05, 1.20)
    ax.set_xlabel("frame index", fontsize=10)
    ax.set_ylabel("similarity / target", fontsize=10)
    ax.set_title(
        f"per-frame similarity score — ALOHA coffee ep {args.episode}  "
        f"(ckpt: {Path(args.sim_ckpt).name})",
        fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    fig.savefig(Path(args.out).with_suffix(".pdf"))
    plt.close(fig)
    print(f"\nwrote {args.out}")
    print(f"wrote {Path(args.out).with_suffix('.pdf')}")

    # quick numerical summary
    print(f"\n--- sim score at notable frames ---")
    for i, (s, c, lbl) in enumerate(milestones):
        next_s = milestones[i + 1][0] if i + 1 < len(milestones) else ep_len
        mf = max(next_s - 1, 0)
        print(f"  M{i+1} {lbl:<22}  "
              f"start={s:4d} sim={sim_scores[s]:+.3f} (target={target[s]:.3f})   "
              f"crit={c:4d} sim={sim_scores[c]:+.3f} (target={target[c]:.3f})   "
              f"milestone={mf:4d} sim={sim_scores[mf]:+.3f} (target={target[mf]:.3f})")


if __name__ == "__main__":
    main()
