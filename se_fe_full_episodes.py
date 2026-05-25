"""Per-episode SE vs FE-proxy sweep over ALL aloha-coffee episodes for one model.

For each episode:
  SE pass: strided real-order frames -> P_t curve.
  FE pass: same number of frames in fixed-seed shuffled order -> P_t curve.

Outputs:
  npz with (n_ep, n_frames) arrays se_curves, fe_curves + per-episode means.
  json summary with per-episode means + SARM-style ρ over 2·N_ep instances.

SARM ρ adapted to binary (no PSE):
  threshold ξ = median over FE-instance means.
  predict SE if  (P_final > 0.8 AND mean(last_third) > 0.6)
              OR mean(P_t) >= ξ  (relaxed since no PSE).
  GT: real=SE, shuffled=FE.
  ρ = (#correct − #wrong) / (2 * N_ep)
"""
import argparse, json, logging, os, sys, time
import numpy as np
import torch
from omegaconf import OmegaConf

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
sys.path.insert(0, MM)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from viva_model import VivaModel
from viva_dataset import VivaDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sefe-full")

COFFEE_DATA = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def load_state_stats(path):
    import ast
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
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def build_dataset(cfg, state_stats_path):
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
    if state_stats_path is not None:
        kwargs["state_stats"] = load_state_stats(state_stats_path)
    return VivaDataset(**kwargs)


def predict_curve(model, ds, t5_b, frame_idxs, ep_global_start, device, dtype, n_steps):
    out = np.empty(len(frame_idxs), dtype=np.float32)
    for i, fi in enumerate(frame_idxs):
        sample = ds.lerobot_dataset[ep_global_start + int(fi)]
        s = sample["observation.state"].float()
        if hasattr(ds, "state_min"):
            sm = torch.as_tensor(ds.state_min, dtype=torch.float32)
            sM = torch.as_tensor(ds.state_max, dtype=torch.float32)
            s = torch.clamp(s, sm, sM); s = (s - sm) / (sM - sm + 1e-8); s = s * 2 - 1
        else:
            s = ds._load_state(sample)
        ch = ds._process_image(sample["observation.images.cam_high"])
        cl = ds._process_image(sample["observation.images.cam_left_wrist"])
        cr = ds._process_image(sample["observation.images.cam_right_wrist"])
        with torch.no_grad():
            r = model.predict_value(
                s.unsqueeze(0).to(device, dtype),
                cl.unsqueeze(0).to(device, dtype),
                cr.unsqueeze(0).to(device, dtype),
                ch.unsqueeze(0).to(device, dtype),
                t5_b, num_inference_steps=n_steps,
            )
        out[i] = float(r["value"][0].float().item())
    return out


def classify(P_t, xi):
    """SARM Eq. 10 collapsed to {SE, not-SE}."""
    third = max(1, len(P_t) // 3)
    if P_t[-1] > 0.8 and P_t[-third:].mean() > 0.6:
        return "SE"
    return "SE" if P_t.mean() >= xi else "FE"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--t5", required=True)
    ap.add_argument("--state_stats", default=None)
    ap.add_argument("--n_frames", type=int, default=30, help="strided frames per episode")
    ap.add_argument("--num_inference_steps", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    device = args.device; dtype = torch.bfloat16
    cfg = OmegaConf.load(args.config)
    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    proj_root = os.path.dirname(cfg_dir)
    for k in ("config_path", "checkpoint_path", "vae_path"):
        v = cfg.model.wan[k]
        if not os.path.isabs(v):
            cfg.model.wan[k] = os.path.join(proj_root, v)

    ds = build_dataset(cfg, args.state_stats)
    model = load_model(args.checkpoint, cfg, device)
    t5_b = torch.load(args.t5, map_location="cpu").unsqueeze(0).to(device, dtype)

    ep_lens = ds._subdataset_episode_lengths[0]
    n_ep = len(ep_lens)
    log.info(f"n_episodes={n_ep}, n_frames/ep={args.n_frames}, steps={args.num_inference_steps}")

    se_curves = np.zeros((n_ep, args.n_frames), dtype=np.float32)
    fe_curves = np.zeros((n_ep, args.n_frames), dtype=np.float32)
    rng = np.random.RandomState(args.seed)

    t0 = time.time()
    for ep_idx in range(n_ep):
        ep_len = int(ep_lens[ep_idx])
        global_start = int(sum(ep_lens[:ep_idx]))
        # strided real order
        if args.n_frames >= ep_len:
            se_order = list(range(ep_len))[: args.n_frames]
        else:
            step = (ep_len - 1) / (args.n_frames - 1)
            se_order = [int(round(i * step)) for i in range(args.n_frames)]
        # shuffled order (sample from a wider pool, then permute)
        pool = list(range(min(ep_len, args.n_frames * 3)))
        fe_order = rng.permutation(pool)[: args.n_frames].tolist()

        se = predict_curve(model, ds, t5_b, se_order, global_start, device, dtype,
                           args.num_inference_steps)
        fe = predict_curve(model, ds, t5_b, fe_order, global_start, device, dtype,
                           args.num_inference_steps)
        se_curves[ep_idx] = se
        fe_curves[ep_idx] = fe
        elapsed = time.time() - t0
        rate = elapsed / ((ep_idx + 1) * args.n_frames * 2)
        remaining = (n_ep - ep_idx - 1) * args.n_frames * 2 * rate
        log.info(f"  ep {ep_idx+1}/{n_ep}  SE={se.mean():.3f}  FE={fe.mean():.3f}  "
                 f"{rate:.2f}s/call  ETA {remaining/60:.1f}min")

    # SARM-ish ρ over 2*n_ep instances
    se_means = se_curves.mean(axis=1)
    fe_means = fe_curves.mean(axis=1)
    xi = float(np.median(fe_means))   # FE-population threshold
    pred_se = [classify(se_curves[i], xi) for i in range(n_ep)]
    pred_fe = [classify(fe_curves[i], xi) for i in range(n_ep)]
    correct = sum(1 for p in pred_se if p == "SE") + sum(1 for p in pred_fe if p == "FE")
    wrong = 2 * n_ep - correct
    rho = (correct - wrong) / (2 * n_ep)
    summary = dict(
        checkpoint=args.checkpoint,
        n_episodes=n_ep,
        n_frames_per_episode=args.n_frames,
        num_inference_steps=args.num_inference_steps,
        xi=xi,
        se_mean=float(se_means.mean()),
        se_std=float(se_means.std()),
        fe_mean=float(fe_means.mean()),
        fe_std=float(fe_means.std()),
        se_minus_fe=float(se_means.mean() - fe_means.mean()),
        se_recall=sum(1 for p in pred_se if p == "SE") / n_ep,
        fe_recall=sum(1 for p in pred_fe if p == "FE") / n_ep,
        rho=rho,
        elapsed_sec=time.time() - t0,
    )
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(args.out_npz, se_curves=se_curves, fe_curves=fe_curves,
             se_means=se_means, fe_means=fe_means)
    log.info(f"\n=== {os.path.basename(os.path.dirname(args.checkpoint))} ===")
    log.info(f"  SE mean={summary['se_mean']:.3f} ± {summary['se_std']:.3f}")
    log.info(f"  FE mean={summary['fe_mean']:.3f} ± {summary['fe_std']:.3f}")
    log.info(f"  SE−FE gap = {summary['se_minus_fe']:+.3f}")
    log.info(f"  SE recall = {summary['se_recall']:.1%}  FE recall = {summary['fe_recall']:.1%}")
    log.info(f"  ρ = {summary['rho']:+.4f}")


if __name__ == "__main__":
    main()
