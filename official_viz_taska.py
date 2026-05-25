"""Apply the 3-task SES model to Task_A (T-shirt folding, agilex) and render
the official_viz layout.  Zero-shot OOD inference (model wasn't trained on
this robot/task) — just to see what value curve our trained model emits.

Loads Task_A directly via pandas + torchvision (different camera key names
from aloha), remaps top_head→cam_high, hand_left→cam_left_wrist,
hand_right→cam_right_wrist.
"""
import argparse, os, sys, time
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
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


def load_state(parquet_path, state_min, state_max):
    df = pd.read_parquet(parquet_path)
    s = np.stack(df["observation.state"].values).astype(np.float32)
    return s


def load_episode_frames(taska_root, ep_idx):
    pq = f"{taska_root}/data/chunk-000/episode_{ep_idx:06d}.parquet"
    state = load_state(pq, None, None)
    mp4s = {}
    for cam in ["top_head", "hand_left", "hand_right"]:
        path = f"{taska_root}/videos/chunk-000/{cam}/episode_{ep_idx:06d}.mp4"
        frames, _, info = torchvision.io.read_video(path, pts_unit="sec")
        mp4s[cam] = frames.numpy()  # (T, H, W, 3) uint8
    T_ = len(state)
    return state, mp4s, T_


def preprocess_image(arr, video_h, video_w):
    """uint8 HWC numpy → tensor [-1, 1] CHW (resized to video_h × video_w)."""
    im = Image.fromarray(arr).convert("RGB").resize((video_w, video_h), Image.LANCZOS)
    x = np.asarray(im).astype(np.float32) / 255.0
    x = (x * 2.0) - 1.0
    return torch.from_numpy(x).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--taska_root", default="/vePFS-East/comp_robot/zundong/Task_A/2026-05-19-v2")
    ap.add_argument("--t5_path", default="/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/fold_shirt.pt")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=80)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)
    video_h, video_w = int(cfg.common.video_height), int(cfg.common.video_width)

    print(f"loading Task_A ep {args.episode} …")
    state_np, mp4s, T_ep = load_episode_frames(args.taska_root, args.episode)
    print(f"  T={T_ep}, state shape={state_np.shape}, cameras={list(mp4s)}")

    # State normalization (same convention as aloha-coffee model: clamp to
    # state_min/state_max and rescale to [-1, 1]).  Agilex state may have a
    # different range — without per-task stats, fall back to ±3.
    sm, sM = -3.0, 3.0
    state_norm = np.clip(state_np, sm, sM)
    state_norm = (state_norm - sm) / (sM - sm + 1e-8) * 2.0 - 1.0   # [-1, 1]
    state_t = torch.from_numpy(state_norm.astype(np.float32))      # (T, 14)

    # Load model
    print(f"loading model …")
    model = load_model(args.checkpoint, cfg, device=args.device)
    t5 = torch.load(args.t5_path, weights_only=False).to(args.device, dtype=model.dtype)

    # Sampled frame indices
    frame_idx = list(range(0, T_ep, args.frame_stride))
    if frame_idx[-1] != T_ep - 1: frame_idx.append(T_ep - 1)
    n = len(frame_idx)
    print(f"  predicting at {n} frames (stride {args.frame_stride})")

    preds, rgb_frames = [], []
    t0 = time.time(); cur = 0
    while cur < n:
        chunk = frame_idx[cur: cur + args.batch_size]
        cam_high  = torch.stack([preprocess_image(mp4s["top_head"][f],   video_h, video_w) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_left  = torch.stack([preprocess_image(mp4s["hand_left"][f],  video_h, video_w) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_right = torch.stack([preprocess_image(mp4s["hand_right"][f], video_h, video_w) for f in chunk]).to(args.device, dtype=model.dtype)
        state_b = state_t[chunk].to(args.device, dtype=model.dtype)
        t5b = t5.unsqueeze(0).expand(len(chunk), -1, -1)
        with torch.no_grad():
            out = model.predict_value(state=state_b, cam_left_wrist=cam_left,
                                       cam_right_wrist=cam_right, cam_high=cam_high,
                                       t5_embeddings=t5b, num_inference_steps=args.num_inference_steps)
        ys = out["value"].float().cpu().numpy()
        for j, f in enumerate(chunk):
            preds.append(float(ys[j]))
            # save raw top_head frame at this t (for display)
            rgb_frames.append(mp4s["top_head"][f])
        cur += len(chunk)
        if cur % 8 == 0 or cur == n:
            print(f"  {cur}/{n}  ({time.time()-t0:.0f}s)")
    x = np.array(frame_idx)
    preds = np.array(preds)

    # Figure (official_viz style)
    fig = plt.figure(figsize=(6.4, 7.2), dpi=110)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.5], hspace=0.18)
    axi = fig.add_subplot(gs[0]); axi.axis("off")
    axv = fig.add_subplot(gs[1])

    img_h = axi.imshow(rgb_frames[0])
    axi.set_title(f"Task_A 2026-05-19-v2  ep{args.episode}", fontsize=11)

    line_full,  = axv.plot(x, preds, color="lightgray", lw=1.2, label="future ŷ")
    line_green, = axv.plot([x[0]], [preds[0]], color="tab:green", lw=1.4, label="ŷ so far")
    cursor = axv.axvline(x[0], color="gray", lw=1.0, ls="--")
    axv.set_xlim(0, T_ep - 1)
    axv.set_ylim(preds.min() - 0.05, max(1.0, preds.max() + 0.05))
    axv.set_xlabel("Timestep"); axv.set_ylabel("Value")
    axv.grid(alpha=0.3)
    axv.legend(loc="lower right", fontsize=8)

    def update(i):
        img_h.set_data(rgb_frames[i])
        line_green.set_data(x[:i+1], preds[:i+1])
        cursor.set_xdata([x[i], x[i]])
        return [img_h, line_green, cursor]

    anim = animation.FuncAnimation(fig, update, frames=n,
                                   interval=1000 / args.fps, blit=False)
    print(f"encoding → {args.out}")
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(args.out, writer=writer)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
