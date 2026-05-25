"""Render an mp4 in the 'value_video' style for one task of the 3-task SES model.

Layout (matches value_video.py):
  TOP : cam_high frame
  BOT : combined plot — multi-critical GT (blue) + model ŷ_t (red dots/line),
        critical_window bands (orange), current-frame cursor (dashed)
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

    # Single-task dataset pointed at the chosen task (NOT multi-task) so its
    # local episode_index lines up with absolute ep_local; we add the offset
    # ourselves for milestones lookup.
    data_path = f"/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/{lerobot_name}"
    ds = VivaDataset(
        data_paths=[data_path],
        video_height=cfg.common.video_height, video_width=cfg.common.video_width,
        future_offset=cfg.dataset.get("future_offset", 50),
        milestones_jsonl=cfg.dataset.milestones_jsonl,
        value_design=value_design,
        subdataset_ep_offsets=[offset],   # so milestones key resolves to offset+ep_local
    )
    ep_lens = ds._subdataset_episode_lengths[0]
    ep_len = ep_lens[args.episode]
    global_start = sum(ep_lens[: args.episode])
    print(f"task={args.task}  ep={args.episode}  T={ep_len}  global_ep={ep_global}")

    # Per-task t5 embedding (from the 3-task config)
    t5_path = next(tc.t5_embedding_path for tc in cfg.dataset.tasks
                   if lerobot_name in tc.data_paths[0])
    t5 = torch.load(t5_path, weights_only=False)

    model = load_model(args.checkpoint, cfg, device=args.device)
    t5 = t5.to(args.device, dtype=model.dtype)

    # Sampled frame indices
    frame_idx = list(range(0, ep_len, args.frame_stride))
    if frame_idx[-1] != ep_len - 1: frame_idx.append(ep_len - 1)

    preds, gts, rgb_frames = [], [], []
    t0 = time.time()
    cur = 0
    while cur < len(frame_idx):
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
            preds.append(float(ys[j])); gts.append(float(s["value"]))
            img = ((s["cam_high"].float().clamp(-1, 1) + 1) / 2 * 255).byte().permute(1, 2, 0).numpy()
            rgb_frames.append(img)
        cur += len(chunk)
        if cur % 20 == 0 or cur == len(frame_idx):
            print(f"  {cur}/{len(frame_idx)}  ({time.time()-t0:.0f}s)")

    x      = np.array(frame_idx)
    preds  = np.array(preds)
    gts    = np.array(gts)

    # Get the full GT curve + critical_windows from milestones for the bottom plot
    v_gt_full = np.array([ds._compute_value(t, ep_len, ep_global)[0] for t in range(ep_len)])
    cws = ds._episode_critical_windows.get(ep_global, [])
    milestones = ds._episode_milestones.get(ep_global, [])

    # Animation
    fig, (axi, axv) = plt.subplots(2, 1, figsize=(6.4, 7.0), dpi=110,
                                    gridspec_kw={"height_ratios": [3, 2]})
    img_h = axi.imshow(rgb_frames[0])
    axi.axis("off")
    title_h = axi.set_title(f"{args.task}  ep{args.episode}  frame 0/{ep_len-1}", fontsize=10)

    # bottom plot
    axv.plot(np.arange(ep_len), v_gt_full, color="tab:blue", lw=1.6, label="multi-critical GT")
    axv.plot(x, preds, "o-", color="tab:red", lw=1.0, ms=4, label="model ŷ_t")
    for s, e in cws: axv.axvspan(s, e, color="orange", alpha=0.20)
    for (s_f, _c) in milestones:
        if s_f > 0: axv.axvline(s_f, color="gray", lw=0.5, ls=":", alpha=0.6)
    axv.set_xlim(0, ep_len - 1); axv.set_ylim(-0.05, 1.10); axv.grid(alpha=0.3)
    axv.set_xlabel("frame"); axv.set_ylabel("value")
    axv.legend(loc="upper left", fontsize=8)
    cursor = axv.axvline(0, color="gray", lw=1.2, ls="--")
    annot_h = axv.set_title("ŷ=0.000  GT=0.000  ordinary", fontsize=9)

    def update(i):
        f = frame_idx[i]
        img_h.set_data(rgb_frames[i])
        title_h.set_text(f"{args.task}  ep{args.episode}  frame {f}/{ep_len-1}")
        cursor.set_xdata([f, f])
        phase = "critical" if any(s <= f < e for s, e in cws) else "ordinary"
        annot_h.set_text(f"ŷ={preds[i]:.3f}  GT={gts[i]:.3f}  {phase}")
        return [img_h, title_h, cursor, annot_h]

    anim = animation.FuncAnimation(fig, update, frames=len(frame_idx),
                                   interval=1000 / args.fps, blit=False)
    print(f"encoding → {args.out}")
    writer = animation.FFMpegWriter(fps=args.fps, codec="libx264", bitrate=2400,
                                    extra_args=["-pix_fmt", "yuv420p"])
    anim.save(args.out, writer=writer)
    print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
