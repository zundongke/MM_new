"""Image-encoder ablation: predict twice per timestep, once with real cam_high/
cam_left/cam_right and once with all three replaced by a constant gray image
(zeros after [-1,1] normalization). Flow-matching init noise is seeded
identically per timestep, so any difference between the two curves is purely
attributable to the visual input.

Overlays:
  - GT value (orange staircase, from VivaDataset._compute_value)
  - pred with real images (green)
  - pred with blind images (purple, dashed)

Reports two MAEs vs GT and the |pred_real - pred_blind| mean delta.
"""
import argparse, os, sys, time
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from omegaconf import OmegaConf
import torchvision

from inference import load_model
from viva_dataset import VivaDataset


def load_episode_frames(taska_root, ep_idx):
    pq = f"{taska_root}/data/chunk-000/episode_{ep_idx:06d}.parquet"
    df = pd.read_parquet(pq)
    state = np.stack(df["observation.state"].values).astype(np.float32)
    mp4s = {}
    for cam in ["top_head", "hand_left", "hand_right"]:
        path = f"{taska_root}/videos/chunk-000/{cam}/episode_{ep_idx:06d}.mp4"
        fr, _, _ = torchvision.io.read_video(path, pts_unit="sec")
        mp4s[cam] = fr.numpy()
    return state, mp4s, len(state)


def preprocess_image(arr, h, w):
    im = Image.fromarray(arr).convert("RGB").resize((w, h), Image.LANCZOS)
    x = (np.asarray(im).astype(np.float32) / 255.0) * 2.0 - 1.0
    return torch.from_numpy(x).permute(2, 0, 1)


def gt_curve(cfg, ep_idx, ep_len):
    vd = cfg.dataset.value_design
    vd_dict = dict(num_stages=int(vd.num_stages),
                   ordinary_steps=int(vd.ordinary_steps),
                   critical_steps=int(vd.critical_steps),
                   v_stage=float(vd.v_stage),
                   future_state_rule=str(vd.future_state_rule),
                   multi_critical=bool(vd.get("multi_critical", False)))
    if "formulation" in vd: vd_dict["formulation"] = str(vd.formulation)
    ds = VivaDataset(
        data_paths=list(cfg.dataset.data_paths),
        video_height=int(cfg.common.video_height),
        video_width=int(cfg.common.video_width),
        future_offset=int(cfg.dataset.future_offset),
        value_design=vd_dict,
        milestones_jsonl=cfg.dataset.milestones_jsonl,
    )
    cws = ds._episode_critical_windows.get(ep_idx, [])
    return np.array([ds._compute_value(t, ep_len, ep_idx)[0] for t in range(ep_len)]), cws


def predict_batch(model, t5, state_b, cam_high, cam_left, cam_right, steps, seed):
    """Run predict_value with seeded flow-matching noise so results are reproducible."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        out = model.predict_value(state=state_b, cam_left_wrist=cam_left,
                                  cam_right_wrist=cam_right, cam_high=cam_high,
                                  t5_embeddings=t5, num_inference_steps=steps)
    return out["value"].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--taska_root", required=True)
    ap.add_argument("--t5_path", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=50)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zero_state", action="store_true",
                    help="in the blind condition, also zero out the state vector")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    H, W = int(cfg.common.video_height), int(cfg.common.video_width)

    print(f"loading Task_A ep {args.episode} …")
    state_np, mp4s, T_ep = load_episode_frames(args.taska_root, args.episode)
    print(f"  T={T_ep}")

    gt_full, cws = gt_curve(cfg, args.episode, T_ep)
    print(f"  gt range [{gt_full.min():.3f}, {gt_full.max():.3f}]")

    state_norm = (np.clip(state_np, -3, 3) + 3) / 6 * 2 - 1
    state_t = torch.from_numpy(state_norm.astype(np.float32))

    print("loading model …")
    model = load_model(args.checkpoint, cfg, device=args.device)
    t5 = torch.load(args.t5_path, weights_only=False).to(args.device, dtype=model.dtype)

    frame_idx = list(range(0, T_ep, args.frame_stride))
    if frame_idx[-1] != T_ep - 1: frame_idx.append(T_ep - 1)
    n = len(frame_idx)
    print(f"  predicting at {n} frames (stride {args.frame_stride})")

    preds_real, preds_blind, rgb_frames = [], [], []
    t0 = time.time(); cur = 0
    while cur < n:
        chunk = frame_idx[cur: cur + args.batch_size]
        cam_high = torch.stack([preprocess_image(mp4s["top_head"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_l    = torch.stack([preprocess_image(mp4s["hand_left"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_r    = torch.stack([preprocess_image(mp4s["hand_right"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_high_blind = torch.zeros_like(cam_high)  # mid-gray in [-1,1] space
        cam_l_blind    = torch.zeros_like(cam_l)
        cam_r_blind    = torch.zeros_like(cam_r)
        state_b = state_t[chunk].to(args.device, dtype=model.dtype)
        state_b_blind = torch.zeros_like(state_b) if args.zero_state else state_b
        t5b = t5.unsqueeze(0).expand(len(chunk), -1, -1)

        seed = args.seed + cur  # different seed per chunk, but identical for real vs blind
        ys_real  = predict_batch(model, t5b, state_b,       cam_high,       cam_l,       cam_r,       args.num_inference_steps, seed)
        ys_blind = predict_batch(model, t5b, state_b_blind, cam_high_blind, cam_l_blind, cam_r_blind, args.num_inference_steps, seed)

        for j, f in enumerate(chunk):
            preds_real.append(float(ys_real[j]))
            preds_blind.append(float(ys_blind[j]))
            rgb_frames.append(mp4s["top_head"][f])
        cur += len(chunk)
        if cur % 8 == 0 or cur == n:
            print(f"  {cur}/{n}  ({time.time()-t0:.0f}s)")

    x = np.array(frame_idx)
    preds_real  = np.array(preds_real)
    preds_blind = np.array(preds_blind)
    gt_at = gt_full[x]
    mae_real  = float(np.abs(preds_real  - gt_at).mean())
    mae_blind = float(np.abs(preds_blind - gt_at).mean())
    delta     = float(np.abs(preds_real - preds_blind).mean())
    print(f"  MAE real  = {mae_real:.4f}")
    print(f"  MAE blind = {mae_blind:.4f}")
    print(f"  mean |real - blind| = {delta:.4f}   (≈0 ⇒ visual encoder ignored)")

    # ---- figure ----
    fig = plt.figure(figsize=(7.0, 7.8), dpi=110)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.9], hspace=0.18)
    axi = fig.add_subplot(gs[0]); axi.axis("off")
    axv = fig.add_subplot(gs[1])

    img_h = axi.imshow(rgb_frames[0])
    ttl = args.title or (f"Task_A ep{args.episode}: image-encoder ablation  "
                        f"MAE real={mae_real:.3f}  blind={mae_blind:.3f}  Δ={delta:.3f}")
    axi.set_title(ttl, fontsize=10)

    axv.plot(np.arange(T_ep), gt_full, color="tab:orange", lw=1.4, label="GT value")
    for cs, ce in cws:
        axv.axvspan(cs, ce, color="orange", alpha=0.08, lw=0)
    axv.plot(x, preds_real,  color="lightgreen", lw=1.0, alpha=0.7)
    axv.plot(x, preds_blind, color="plum",       lw=1.0, alpha=0.7)
    blind_label = "pred (gray cams + zero state)" if args.zero_state else "pred (gray cams)"
    line_real,  = axv.plot([x[0]], [preds_real[0]],  color="tab:green",  lw=1.7, label="pred (real cams + state)")
    line_blind, = axv.plot([x[0]], [preds_blind[0]], color="tab:purple", lw=1.7, ls="--", label=blind_label)
    cursor = axv.axvline(x[0], color="gray", lw=1.0, ls=":")

    axv.set_xlim(0, T_ep - 1)
    y_lo = min(gt_full.min(), preds_real.min(), preds_blind.min()) - 0.05
    y_hi = max(gt_full.max(), preds_real.max(), preds_blind.max(), 1.0) + 0.05
    axv.set_ylim(y_lo, y_hi)
    axv.set_xlabel("Timestep"); axv.set_ylabel("Value")
    axv.grid(alpha=0.3)
    axv.legend(loc="lower right", fontsize=8)

    def update(i):
        img_h.set_data(rgb_frames[i])
        line_real.set_data(x[:i+1], preds_real[:i+1])
        line_blind.set_data(x[:i+1], preds_blind[:i+1])
        cursor.set_xdata([x[i], x[i]])
        return [img_h, line_real, line_blind, cursor]

    anim = animation.FuncAnimation(fig, update, frames=n,
                                   interval=1000 / args.fps, blit=False)
    print(f"encoding → {args.out}")
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(args.out, writer=writer)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
