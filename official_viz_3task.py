"""Render the 'official_viz' style mp4 (cam_high + single value plot with
green-prefix vs gray-future split) for one task of the 3-task SES model.

Layout (matches official_viz_ep0_step7000.mp4):
  TOP : cam_high frame  (large)
  BOT : single value plot — green = ŷ_t up to current frame, gray = ŷ_t after.
        Cursor (dashed) at current frame.
"""
import argparse, os, sys, time
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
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

TASK_MAP = {
    "towel":  ("aloha_static_towel",  0),
    "candy":  ("aloha_static_candy",  100),
    "coffee": ("aloha_static_coffee", 200),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", required=True, choices=list(TASK_MAP))
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--frame_stride", type=int, default=10)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    lerobot_name, offset = TASK_MAP[args.task]
    ep_global = args.episode + offset

    cfg = OmegaConf.load(args.config)
    vd = cfg.dataset.value_design
    value_design = dict(num_stages=int(vd.num_stages), ordinary_steps=int(vd.ordinary_steps),
                        critical_steps=int(vd.critical_steps), v_stage=float(vd.v_stage),
                        future_state_rule=str(vd.future_state_rule),
                        multi_critical=bool(vd.get('multi_critical', False)),
                        formulation=str(vd.get('formulation', 'multi_critical_flat')))

    data_path = f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
    ds = VivaDataset(
        data_paths=[data_path],
        video_height=cfg.common.video_height, video_width=cfg.common.video_width,
        future_offset=cfg.dataset.get("future_offset", 50),
        milestones_jsonl=cfg.dataset.milestones_jsonl,
        value_design=value_design,
        subdataset_ep_offsets=[offset],
    )
    ep_lens = ds._subdataset_episode_lengths[0]
    ep_len = ep_lens[args.episode]
    global_start = sum(ep_lens[: args.episode])

    t5_path = next(tc.t5_embedding_path for tc in cfg.dataset.tasks
                   if lerobot_name in tc.data_paths[0])
    model = load_model(args.checkpoint, cfg, device=args.device)
    t5 = torch.load(t5_path, weights_only=False).to(args.device, dtype=model.dtype)

    frame_idx = list(range(0, ep_len, args.frame_stride))
    if frame_idx[-1] != ep_len - 1: frame_idx.append(ep_len - 1)
    n = len(frame_idx)

    preds, rgb_frames = [], []
    t0 = time.time(); cur = 0
    while cur < n:
        chunk = frame_idx[cur: cur + args.batch_size]
        samples = [ds[global_start + f] for f in chunk]
        cam_high  = torch.stack([s["cam_high"]        for s in samples]).to(args.device, dtype=model.dtype)
        cam_left  = torch.stack([s["cam_left_wrist"]  for s in samples]).to(args.device, dtype=model.dtype)
        cam_right = torch.stack([s["cam_right_wrist"] for s in samples]).to(args.device, dtype=model.dtype)
        state     = torch.stack([s["state"]           for s in samples]).to(args.device, dtype=model.dtype)
        t5b = t5.unsqueeze(0).expand(len(samples), -1, -1)
        with torch.no_grad():
            out = model.predict_value(state=state, cam_left_wrist=cam_left,
                                       cam_right_wrist=cam_right, cam_high=cam_high,
                                       t5_embeddings=t5b, num_inference_steps=args.num_inference_steps)
        ys = out["value"].float().cpu().numpy()
        for j, s in enumerate(samples):
            preds.append(float(ys[j]))
            img = ((s["cam_high"].float().clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 0).numpy()
            rgb_frames.append(img)
        cur += len(chunk)
        if cur % 20 == 0 or cur == n:
            print(f"  {cur}/{n}  ({time.time()-t0:.0f}s)")
    x = np.array(frame_idx)
    preds = np.array(preds)

    # Figure
    fig = plt.figure(figsize=(6.4, 7.2), dpi=110)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.5], hspace=0.18)
    axi = fig.add_subplot(gs[0]); axi.axis("off")
    axv = fig.add_subplot(gs[1])

    img_h = axi.imshow(rgb_frames[0])
    axi.set_title(f"Ep{args.episode}", fontsize=11)

    # Pre-plot full curve in gray; we'll overlay the "played" segment in green
    line_full,  = axv.plot(x, preds, color="lightgray", lw=1.2, label="future ŷ")
    line_green, = axv.plot([x[0]], [preds[0]], color="tab:green", lw=1.4, label="ŷ so far")
    cursor = axv.axvline(x[0], color="gray", lw=1.0, ls="--")
    axv.set_xlim(0, ep_len - 1)
    axv.set_ylim(preds.min() - 0.05, max(1.0, preds.max() + 0.05))
    axv.set_xlabel("Timestep"); axv.set_ylabel("Value")
    axv.grid(alpha=0.3)
    axv.legend(loc="lower right", fontsize=8)

    def update(i):
        f = frame_idx[i]
        img_h.set_data(rgb_frames[i])
        line_green.set_data(x[:i+1], preds[:i+1])
        cursor.set_xdata([f, f])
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
