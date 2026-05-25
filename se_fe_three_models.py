"""SE vs FE-proxy comparison for 3 trained checkpoints on aloha-coffee ep 0.

  - V1ms (ours)
  - V2md (ours)
  - canonical ViVa step_11000 (baseline)

For each model:
  SE: first N frames of coffee ep0 in chronological order.
  FE: same N frames in a fixed-seed random permutation (no temporal monotonicity).

Output: 2-panel PNG (left = SE curves overlaid for 3 models; right = FE curves
overlaid for the same 3 models), + an .npz with all curves.
"""
import argparse, ast, logging, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
sys.path.insert(0, MM)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from viva_model import VivaModel
from viva_dataset import VivaDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sefe3")

COFFEE_DATA = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"
T5_COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_old/t5_coffee.pt"
T5_STACKBOX = "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/t5_stack_box.pt"

MODELS = [
    dict(name="V1ms (ours)",
         ckpt=f"{MM}/data/exps/viva-AlohaCofMC-V1ms-0520.1334/checkpoint_step_500",
         cfg=f"{MM}/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml",
         t5=T5_COFFEE, state_stats=None, color="tab:blue"),
    dict(name="V2md (ours)",
         ckpt=f"{MM}/data/exps/viva-AlohaCofMC-V2md-0520.1334/checkpoint_step_500",
         cfg=f"{MM}/config/train_viva-AlohaCofMC-V2md-0520.1334.yaml",
         t5=T5_COFFEE, state_stats=None, color="tab:green"),
    dict(name="ViVa baseline (step 11k)",
         ckpt="/vePFS-East/comp_robot/zundong/ViVa/data/exps/full-3task-aloha-VGV5B-0513.0908/checkpoint_step_11000",
         cfg="/vePFS-East/comp_robot/zundong/ViVa/config/train_full_repro.yaml",
         t5=T5_STACKBOX,
         state_stats="/vePFS-East/comp_robot/zundong/ViVa/data/exps/full-3task-aloha-VGV5B-0513.0908/state_stats.txt",
         color="tab:red"),
]


def load_state_stats(path):
    with open(path) as f:
        for line in f:
            if line.startswith("state_min ="):
                lo = ast.literal_eval(line.split("=", 1)[1].strip())
            elif line.startswith("state_max ="):
                hi = ast.literal_eval(line.split("=", 1)[1].strip())
    return dict(state_min=np.array(lo, dtype=np.float32),
                state_max=np.array(hi, dtype=np.float32))


def load_model(ckpt, cfg, device):
    from safetensors.torch import load_file
    model = VivaModel(cfg)
    sd = load_file(os.path.join(ckpt, "model.safetensors"))
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log.info(f"  loaded ckpt — missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


def build_dataset(cfg, state_stats):
    """For canonical ViVa we override the data path to coffee-only and pass
    state_stats explicitly so the loader doesn't try to recompute."""
    kwargs = dict(
        data_paths=[COFFEE_DATA],
        video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.get("future_offset", 50)),
    )
    if hasattr(cfg.dataset, "value_design"):
        vd = cfg.dataset.value_design
        kwargs["value_design"] = dict(
            num_stages=int(vd.num_stages),
            ordinary_steps=int(vd.ordinary_steps),
            critical_steps=int(vd.critical_steps),
            v_stage=float(vd.v_stage),
            future_state_rule=str(vd.future_state_rule),
            multi_critical=bool(vd.get("multi_critical", False)),
        )
    if state_stats is not None:
        kwargs["state_stats"] = load_state_stats(state_stats)
    return VivaDataset(**kwargs)


def predict_curve(model, ds, t5_path, frame_idxs, ep_global_start, device, dtype,
                  num_inference_steps):
    t5_b = torch.load(t5_path, map_location="cpu").unsqueeze(0).to(device, dtype)
    preds = np.empty(len(frame_idxs), dtype=np.float32)
    for i, fi in enumerate(frame_idxs):
        sample = ds.lerobot_dataset[ep_global_start + int(fi)]
        # state normalize (handles either dataset-attr or attached state_stats)
        state = sample["observation.state"].float()
        if hasattr(ds, "state_min"):
            sm = torch.as_tensor(ds.state_min, dtype=torch.float32)
            sM = torch.as_tensor(ds.state_max, dtype=torch.float32)
            state = torch.clamp(state, sm, sM)
            state = (state - sm) / (sM - sm + 1e-8)
            state = state * 2 - 1
        else:
            state = ds._load_state(sample)
        ch = ds._process_image(sample["observation.images.cam_high"])
        cl = ds._process_image(sample["observation.images.cam_left_wrist"])
        cr = ds._process_image(sample["observation.images.cam_right_wrist"])
        with torch.no_grad():
            out = model.predict_value(
                state.unsqueeze(0).to(device, dtype),
                cl.unsqueeze(0).to(device, dtype),
                cr.unsqueeze(0).to(device, dtype),
                ch.unsqueeze(0).to(device, dtype),
                t5_b, num_inference_steps=num_inference_steps,
            )
        preds[i] = float(out["value"][0].float().item())
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--n_frames", type=int, default=50)
    ap.add_argument("--num_inference_steps", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_png", default=f"{MM}/data/exps/eval_three_versions/se_fe_three_models.png")
    ap.add_argument("--out_npz", default=f"{MM}/data/exps/eval_three_versions/se_fe_three_models.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = args.device; dtype = torch.bfloat16

    # Get episode length once (use the first model's dataset path).
    log.info("Probing episode length…")
    cfg0 = OmegaConf.load(MODELS[0]["cfg"])
    probe = build_dataset(cfg0, None)
    ep_lens = probe._subdataset_episode_lengths[0]
    ep_len = int(ep_lens[args.episode])
    ep_start = int(sum(ep_lens[: args.episode]))
    log.info(f"episode {args.episode}: len={ep_len}  global_start={ep_start}")
    N = min(args.n_frames, ep_len)
    se_order = list(range(N))
    rng = np.random.RandomState(args.seed)
    # Shuffled order: draw from a wider pool to avoid just permuting the first N
    pool = min(N * 2, ep_len)
    fe_order = rng.permutation(pool)[:N].tolist()
    log.info(f"SE: first {N} frames in order  |  FE: {N} frames sampled from first {pool} in random order")
    del probe

    curves = []
    for m in MODELS:
        log.info(f"=== {m['name']} ===")
        cfg = OmegaConf.load(m["cfg"])
        # Normalize wan paths to absolute (baseline config uses relative paths
        # that fail to resolve from this CWD).
        cfg_dir = os.path.dirname(os.path.abspath(m["cfg"]))
        proj_root = os.path.dirname(cfg_dir)  # config/ → project root
        for k in ("config_path", "checkpoint_path", "vae_path"):
            v = cfg.model.wan[k]
            if not os.path.isabs(v):
                cfg.model.wan[k] = os.path.join(proj_root, v)
        ds = build_dataset(cfg, m["state_stats"])
        model = load_model(m["ckpt"], cfg, device)
        log.info(f"  SE pass ({N} frames)")
        se = predict_curve(model, ds, m["t5"], se_order, ep_start, device, dtype, args.num_inference_steps)
        log.info(f"  FE pass ({N} frames)")
        fe = predict_curve(model, ds, m["t5"], fe_order, ep_start, device, dtype, args.num_inference_steps)
        log.info(f"  SE summary  min/mean/max = {se.min():.3f} / {se.mean():.3f} / {se.max():.3f}")
        log.info(f"  FE summary  min/mean/max = {fe.min():.3f} / {fe.mean():.3f} / {fe.max():.3f}")
        curves.append(dict(name=m["name"], color=m["color"], se=se, fe=fe))
        # free GPU memory between models
        del model; torch.cuda.empty_cache()

    # Save raw curves
    save_dict = {"se_order": np.array(se_order), "fe_order": np.array(fe_order),
                 "ep_len": np.int64(ep_len), "episode": np.int64(args.episode)}
    for c in curves:
        key = c["name"].split()[0]  # V1ms / V2md / ViVa
        save_dict[f"{key}_se"] = c["se"]
        save_dict[f"{key}_fe"] = c["fe"]
    np.savez(args.out_npz, **save_dict)
    log.info(f"saved curves → {args.out_npz}")

    # Plot: 2 panels — SE left, FE right; one line per model in each
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), dpi=120, sharey=True)
    ax = axes[0]
    # GT diagonal (linear progress in [0,1]): same for all models on SE
    gt = np.linspace(0, 1, N)
    ax.plot(np.arange(N), gt, "--", color="gray", lw=0.8, alpha=0.6, label="GT linear (0→1)")
    for c in curves:
        ax.plot(np.arange(N), c["se"], color=c["color"], lw=1.8, label=f"{c['name']}  (mean={c['se'].mean():.2f})")
    ax.set_xlabel("frame index (real order)")
    ax.set_ylabel("predicted value  ∈ [0, 1]")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, color="gray", lw=0.4, ls=":", alpha=0.5)
    ax.set_title(f"SE — coffee ep{args.episode}, first {N} frames in chronological order\n"
                 f"All three models should produce monotonically rising values")
    ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1]
    for c in curves:
        ax.plot(np.arange(N), c["fe"], color=c["color"], lw=1.8,
                label=f"{c['name']}  (mean={c['fe'].mean():.2f}, std={c['fe'].std():.2f})")
    ax.set_xlabel("inference step (shuffled order)")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, color="gray", lw=0.4, ls=":", alpha=0.5)
    ax.set_title(f"FE proxy — same {N} frames in random order (seed {args.seed})\n"
                 f"Observation-grounded models should NOT decay monotonically")
    ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3)

    fig.suptitle(f"SE vs FE-proxy — three-model comparison on aloha-coffee", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out_png)
    log.info(f"saved plot → {args.out_png}")

    # Quick quantitative summary: ρ-like score
    # SE-pass: model is "correct" iff its mean(SE) >= 0.5 (treats as success).
    # FE-pass: model is "correct" iff its mean(FE) < 0.5 (treats as not-success).
    print("\nSimple SE/FE recognition score (mean(curve) vs 0.5 threshold):")
    print(f"  {'model':<28s}  {'SE_mean':>8s}  {'FE_mean':>8s}  {'SE_ok':>6s}  {'FE_ok':>6s}")
    for c in curves:
        se_ok = c["se"].mean() >= 0.5
        fe_ok = c["fe"].mean() < 0.5
        print(f"  {c['name']:<28s}  {c['se'].mean():>8.3f}  {c['fe'].mean():>8.3f}  {str(se_ok):>6s}  {str(fe_ok):>6s}")


if __name__ == "__main__":
    main()
