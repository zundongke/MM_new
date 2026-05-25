"""
SARM MAE + RHO_END for a ViVa checkpoint on RoboReward val.jsonl.

For each episode mp4, decode the last frame, run predict_value, map ŷ∈[0,1]
to integer reward r̂ = clamp(round(4·ŷ + 1), 1, 5), then:
  - MAE = mean |r̂ - r*|
  - RHO_END = (#correct_class - #wrong_class) / N
    where class on the 1..5 rubric: SE←5, PSE←{2,3,4}, FE←1
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import load_model

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


def rubric_class(r):
    if r == 5:
        return "SE"
    if r == 1:
        return "FE"
    return "PSE"


def process_frame(frame_np, target_h, target_w):
    img = torch.from_numpy(frame_np).permute(2, 0, 1).float() / 255.0
    _, h, w = img.shape
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    img = F.interpolate(img.unsqueeze(0), size=(new_h, new_w),
                        mode='bilinear', align_corners=False).squeeze(0)
    pad_h, pad_w = target_h - new_h, target_w - new_w
    img = F.pad(img, (pad_w // 2, pad_w - pad_w // 2,
                      pad_h // 2, pad_h - pad_h // 2), value=0)
    return img


def load_last_frame(path, target_h, target_w):
    import decord
    vr = decord.VideoReader(path, num_threads=1)
    if len(vr) < 1:
        raise ValueError("empty video")
    frame = vr[len(vr) - 1].asnumpy()
    return process_frame(frame, target_h, target_w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--jsonl",
                    default="/vePFS-East/comp_robot/zundong/RoboReward/training/val.jsonl")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    config = OmegaConf.load(args.config)
    H = config.common.video_height
    W = config.common.video_width

    rows = [json.loads(l) for l in open(args.jsonl) if l.strip()]
    if args.max_episodes is not None:
        rows = rows[:args.max_episodes]
    logger.info(f"Eval episodes: {len(rows)} from {args.jsonl}")

    model = load_model(args.checkpoint, config, device=args.device)
    model.eval()

    preds_y = []
    gt_r = []
    paths_ok = []

    t0 = time.time()
    i = 0
    while i < len(rows):
        batch_imgs = []
        batch_gt = []
        batch_path = []
        while i < len(rows) and len(batch_imgs) < args.batch_size:
            try:
                img = load_last_frame(rows[i]["video"], H, W)
                batch_imgs.append(img)
                batch_gt.append(int(rows[i]["reward"]))
                batch_path.append(rows[i]["video"])
            except Exception as e:
                logger.warning(f"skip {rows[i]['video']}: {e}")
            i += 1
        if not batch_imgs:
            continue

        B = len(batch_imgs)
        cam = torch.stack(batch_imgs).to(args.device, dtype=model.dtype)
        state = torch.zeros(B, 14, device=args.device, dtype=model.dtype)
        t5 = torch.zeros(B, 4, 4096, device=args.device, dtype=model.dtype)

        out = model.predict_value(
            state=state, cam_left_wrist=cam, cam_right_wrist=cam,
            cam_high=cam, t5_embeddings=t5,
            num_inference_steps=args.num_inference_steps,
        )
        ys = out['value'].float().cpu().numpy()
        for j in range(B):
            preds_y.append(float(ys[j]))
            gt_r.append(batch_gt[j])
            paths_ok.append(batch_path[j])

        elapsed = time.time() - t0
        logger.info(f"  {len(preds_y)}/{len(rows)} elapsed={elapsed:.1f}s")

    preds_y = np.array(preds_y)
    gt_r = np.array(gt_r)
    pred_r = np.clip(np.round(4 * preds_y + 1), 1, 5).astype(int)

    mae = np.abs(pred_r - gt_r).mean()
    mae_continuous = np.abs((4 * preds_y + 1) - gt_r).mean()

    gt_cls = np.array([rubric_class(r) for r in gt_r])
    pred_cls = np.array([rubric_class(int(r)) for r in pred_r])
    correct = (gt_cls == pred_cls).sum()
    wrong = len(gt_cls) - correct
    rho_end = (correct - wrong) / len(gt_cls)

    print("\n========= Eval (val.jsonl, end-frame) =========")
    print(f"checkpoint: {args.checkpoint}")
    print(f"episodes evaluated: {len(preds_y)}")
    print(f"inference steps per frame: {args.num_inference_steps}")
    print(f"elapsed: {time.time()-t0:.1f}s\n")

    print(f"  MAE  (integer reward)   = {mae:.4f}")
    print(f"  MAE  (continuous)       = {mae_continuous:.4f}")
    print(f"  RHO_END                 = {rho_end:+.4f}   correct={correct}/{len(gt_cls)}")
    print(f"\n  ŷ stats: mean={preds_y.mean():.4f}  std={preds_y.std():.4f}  "
          f"min={preds_y.min():.4f}  max={preds_y.max():.4f}")

    print(f"\n  GT class counts:   "
          + ", ".join(f"{c}={(gt_cls==c).sum()}" for c in ["FE", "PSE", "SE"]))
    print(f"  Pred class counts: "
          + ", ".join(f"{c}={(pred_cls==c).sum()}" for c in ["FE", "PSE", "SE"]))

    print(f"\n  GT reward counts:  "
          + ", ".join(f"r={r}: {(gt_r==r).sum()}" for r in [1, 2, 3, 4, 5]))
    print(f"  Pred reward counts:"
          + ", ".join(f"r={r}: {(pred_r==r).sum()}" for r in [1, 2, 3, 4, 5]))

    print(f"\n  Per-GT-reward bias (pred − gt):")
    for r in [1, 2, 3, 4, 5]:
        m = gt_r == r
        if m.sum():
            print(f"    r*={r} (n={m.sum():>3d})  mean ŷ={preds_y[m].mean():.3f}  "
                  f"mean r̂={(pred_r[m]).mean():.2f}  bias={(pred_r[m]-r).mean():+.2f}")
    print("===============================================\n")

    out_path = args.out or os.path.join(args.checkpoint, "eval_val_jsonl.json")
    with open(out_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "n_episodes": int(len(preds_y)),
            "num_inference_steps": args.num_inference_steps,
            "MAE_int": float(mae),
            "MAE_continuous": float(mae_continuous),
            "RHO_END": float(rho_end),
            "predictions": [
                {"video": paths_ok[k], "gt_reward": int(gt_r[k]),
                 "pred_y": float(preds_y[k]), "pred_reward": int(pred_r[k]),
                 "gt_class": str(gt_cls[k]), "pred_class": str(pred_cls[k])}
                for k in range(len(preds_y))
            ],
        }, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
