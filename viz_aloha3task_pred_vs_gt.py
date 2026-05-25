"""Pred-vs-GT viz for a 3-task aloha episode (towel/candy/coffee). Uses MM/ViVa's
VivaDataset for GT and load_model+predict_value for pred. Outputs an animated
MP4 with cam_high on top + GT (orange) and pred-real (green) curves below.
"""
import argparse, math, os, sys, time
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import pandas as pd
import torch, torchvision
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

from inference import load_model
from viva_dataset import VivaDataset


# Map task name → (data_root, t5_path, global_ep_offset)
TASKS = {
    "towel":  ("/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_towel",
               "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/fold_shirt.pt",       0),
    "candy":  ("/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_candy",
               "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/t5_clean_paper_towel.pt", 100),
    "coffee": ("/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee",
               "/vePFS-East/comp_robot/zundong/ViVa/data/t5_embedding/t5_stack_box.pt",     200),
}


def load_episode(data_root, ep):
    pq = f"{data_root}/data/chunk-000/episode_{ep:06d}.parquet"
    df = pd.read_parquet(pq)
    state = np.stack(df["observation.state"].values).astype(np.float32)
    mp4s = {}
    for cam in ["cam_high", "cam_left_wrist", "cam_right_wrist"]:
        path = f"{data_root}/videos/chunk-000/observation.images.{cam}/episode_{ep:06d}.mp4"
        fr, _, _ = torchvision.io.read_video(path, pts_unit="sec")
        mp4s[cam] = fr.numpy()
    return state, mp4s, len(state)


def preprocess(arr, h, w):
    im = Image.fromarray(arr).convert("RGB").resize((w, h), Image.LANCZOS)
    x = (np.asarray(im).astype(np.float32) / 255.0) * 2.0 - 1.0
    return torch.from_numpy(x).permute(2, 0, 1)


def gt_curve(cfg, ep_global, ep_len):
    vd = cfg.dataset.value_design
    ds = VivaDataset(
        task_configs=[dict(t) for t in cfg.dataset.tasks],
        video_height=int(cfg.common.video_height),
        video_width=int(cfg.common.video_width),
        future_offset=int(cfg.dataset.future_offset),
        value_design=dict(vd),
        milestones_jsonl=cfg.dataset.milestones_jsonl,
        subdataset_ep_offsets=list(cfg.dataset.subdataset_ep_offsets),
    )
    cws = ds._episode_critical_windows.get(ep_global, [])
    return np.array([ds._compute_value(t, ep_len, ep_global)[0] for t in range(ep_len)]), cws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", choices=list(TASKS), default="towel")
    ap.add_argument("--ep", type=int, default=0,
                    help="local episode index within the task")
    ap.add_argument("--frame_stride", type=int, default=20)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data_root, t5_path, off = TASKS[args.task]
    ep_global = off + args.ep
    cfg = OmegaConf.load(args.config)
    H, W = int(cfg.common.video_height), int(cfg.common.video_width)

    print(f"loading {args.task} ep {args.ep} (global {ep_global}) …")
    state_np, mp4s, T = load_episode(data_root, args.ep)
    print(f"  T={T}")

    print("building GT …")
    gt_full, cws = gt_curve(cfg, ep_global, T)
    M = sum(ce-cs for cs,ce in cws)
    print(f"  GT range [{gt_full.min():.3f},{gt_full.max():.3f}]  #cws={len(cws)}  M={M}")

    state_norm = (np.clip(state_np, -3, 3) + 3) / 6 * 2 - 1
    state_t = torch.from_numpy(state_norm.astype(np.float32))

    print("loading model …")
    model = load_model(args.checkpoint, cfg, device=args.device)
    t5 = torch.load(t5_path, weights_only=False).to(args.device, dtype=model.dtype)

    frame_idx = list(range(0, T, args.frame_stride))
    if frame_idx[-1] != T - 1: frame_idx.append(T - 1)
    n = len(frame_idx)
    print(f"  predicting at {n} frames (stride {args.frame_stride})")

    preds, rgb_frames = [], []
    t0 = time.time(); cur = 0
    while cur < n:
        chunk = frame_idx[cur: cur + args.batch_size]
        cam_high = torch.stack([preprocess(mp4s["cam_high"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_l    = torch.stack([preprocess(mp4s["cam_left_wrist"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        cam_r    = torch.stack([preprocess(mp4s["cam_right_wrist"][f], H, W) for f in chunk]).to(args.device, dtype=model.dtype)
        state_b = state_t[chunk].to(args.device, dtype=model.dtype)
        t5b = t5.unsqueeze(0).expand(len(chunk), -1, -1)
        torch.manual_seed(args.seed + cur); torch.cuda.manual_seed_all(args.seed + cur)
        with torch.no_grad():
            out = model.predict_value(state=state_b, cam_left_wrist=cam_l,
                                      cam_right_wrist=cam_r, cam_high=cam_high,
                                      t5_embeddings=t5b,
                                      num_inference_steps=args.num_inference_steps)
        ys = out["value"].float().cpu().numpy()
        for j, f in enumerate(chunk):
            preds.append(float(ys[j])); rgb_frames.append(mp4s["cam_high"][f])
        cur += len(chunk)
        if cur % 16 == 0 or cur == n:
            print(f"  {cur}/{n}  ({time.time()-t0:.0f}s)")
    x = np.array(frame_idx)
    preds = np.array(preds)
    gt_at = gt_full[x]
    mae = float(np.abs(preds - gt_at).mean())
    print(f"  MAE pred vs GT @ {n} sampled frames: {mae:.4f}")

    fig = plt.figure(figsize=(6.8, 7.4), dpi=110)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.8], hspace=0.18)
    axi = fig.add_subplot(gs[0]); axi.axis("off")
    axv = fig.add_subplot(gs[1])

    img_h = axi.imshow(rgb_frames[0])
    ttl = args.title or f"3-task aloha {args.task} ep{args.ep}  MAE={mae:.3f}"
    axi.set_title(ttl, fontsize=10)

    axv.plot(np.arange(T), gt_full, color="tab:orange", lw=1.4, label="GT value")
    for cs, ce in cws:
        axv.axvspan(cs, ce, color="red", alpha=0.10, lw=0)
    axv.plot(x, preds, color="lightgreen", lw=1.0, alpha=0.7)
    line_pred, = axv.plot([x[0]], [preds[0]], color="tab:green", lw=1.7, label="pred ŷ so far")
    cursor = axv.axvline(x[0], color="gray", lw=1.0, ls=":")
    axv.set_xlim(0, T-1)
    y_lo = min(gt_full.min(), preds.min()) - 0.05
    y_hi = max(gt_full.max(), preds.max(), 1.0) + 0.05
    axv.set_ylim(y_lo, y_hi)
    axv.set_xlabel("frame"); axv.set_ylabel("value")
    axv.grid(alpha=0.3); axv.legend(loc="lower right", fontsize=8)

    def update(i):
        img_h.set_data(rgb_frames[i])
        line_pred.set_data(x[:i+1], preds[:i+1])
        cursor.set_xdata([x[i], x[i]])
        return [img_h, line_pred, cursor]

    anim = animation.FuncAnimation(fig, update, frames=n,
                                   interval=1000 / args.fps, blit=False)
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    print(f"encoding → {args.out}")
    anim.save(args.out, writer=writer)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
