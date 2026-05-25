"""
Eval a trained ViVa checkpoint against milestones_val.

For each (episode, stage, frame_in_clip) we know the true V-time/V-sim signal
from the same formula used at training time (real stage labels). We run
predict_value on each frame and report MSE/MAE overall + by region + by stage.
"""

import argparse
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from inference import load_model
from roboreward_dataset import MilestonesDataset
from viva_dataset import viva_collate_fn

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--videos_root",
                    default="/vePFS-East/comp_robot/zundong/RoboReward/milestones_val/videos")
    ap.add_argument("--max_episodes", type=int, default=50,
                    help="Subsample episodes for tractable eval time")
    ap.add_argument("--num_inference_steps", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None,
                    help="Where to write per-frame predictions JSON (defaults to ckpt_dir/eval_milestones.json)")
    args = ap.parse_args()

    config = OmegaConf.load(args.config)

    ds = MilestonesDataset(
        videos_root=args.videos_root,
        video_height=config.common.video_height,
        video_width=config.common.video_width,
        ordinary_frames=int(config.dataset.get('ordinary_frames', 9)),
        critical_frames=int(config.dataset.get('critical_frames', 4)),
        v_stage=float(config.dataset.get('v_stage', 1.0)),
        frame_stride=1,
        max_episodes=args.max_episodes,
    )
    logger.info(f"Eval samples: {len(ds)} ({args.max_episodes} episodes)")

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=2,
        collate_fn=viva_collate_fn, drop_last=False,
    )

    model = load_model(args.checkpoint, config, device=args.device)
    model.eval()

    all_pred = []
    all_true = []
    all_stage_idx = []
    all_is_crit = []
    all_n_stages = []
    all_ep_idx = []
    all_frame = []

    # Pre-build a parallel stage-info index from ds so we can recover (ep_idx, stage_idx, n_stages)
    flat_meta = []
    for ep_idx, stage_idx, fic in ds.flat_index:
        flat_meta.append((ep_idx, stage_idx, fic, ds.episodes[ep_idx]['n_stages']))

    t0 = time.time()
    cursor = 0
    for bi, batch in enumerate(loader):
        if batch is None:
            continue
        B = batch['state'].shape[0]
        state = batch['state'].to(args.device, dtype=model.dtype)
        cam_high = batch['cam_high'].to(args.device, dtype=model.dtype)
        cam_left = batch['cam_left_wrist'].to(args.device, dtype=model.dtype)
        cam_right = batch['cam_right_wrist'].to(args.device, dtype=model.dtype)
        t5_emb = torch.zeros(B, 4, 4096, device=args.device, dtype=model.dtype)

        out = model.predict_value(
            state=state, cam_left_wrist=cam_left, cam_right_wrist=cam_right,
            cam_high=cam_high, t5_embeddings=t5_emb,
            num_inference_steps=args.num_inference_steps,
        )
        pred_value = out['value'].float().cpu().numpy()  # [B] in [0,1]
        true_value = batch['value'].numpy()
        is_crit = batch['is_critical'].numpy()

        for i in range(B):
            ep_idx, stage_idx, fic, n_stages = flat_meta[cursor + i]
            all_pred.append(float(pred_value[i]))
            all_true.append(float(true_value[i]))
            all_stage_idx.append(int(stage_idx))
            all_is_crit.append(bool(is_crit[i]))
            all_n_stages.append(int(n_stages))
            all_ep_idx.append(int(ep_idx))
            all_frame.append(int(fic))
        cursor += B

        # Stream every batch's predictions to a partial JSONL so an aborted run
        # still yields usable data.
        if args.out:
            partial_path = args.out + ".partial.jsonl"
            with open(partial_path, "a") as f:
                start = cursor - B
                for j in range(B):
                    f.write(__import__('json').dumps({
                        "ep": int(all_ep_idx[start + j]),
                        "stage": int(all_stage_idx[start + j]),
                        "frame": int(all_frame[start + j]),
                        "n_stages": int(all_n_stages[start + j]),
                        "pred": float(all_pred[start + j]),
                        "true": float(all_true[start + j]),
                        "is_critical": bool(all_is_crit[start + j]),
                    }) + "\n")

        if bi % 10 == 0:
            logger.info(f"  batch {bi+1}/{len(loader)} ({cursor}/{len(ds)}) "
                        f"elapsed {time.time()-t0:.1f}s")

    pred = np.array(all_pred)
    true = np.array(all_true)
    err = pred - true
    crit = np.array(all_is_crit)
    sidx = np.array(all_stage_idx)

    def stats(mask, label):
        if mask.sum() == 0:
            print(f"  {label:18s}  (no samples)")
            return
        e = err[mask]
        print(f"  {label:18s}  n={mask.sum():5d}  MSE={(e**2).mean():.5f}  "
              f"MAE={np.abs(e).mean():.5f}  bias={e.mean():+.5f}")

    print("\n=========== Eval Summary ===========")
    print(f"checkpoint: {args.checkpoint}")
    print(f"val frames: {len(pred)} from {args.max_episodes} episodes")
    print(f"inference steps per frame: {args.num_inference_steps}")
    print(f"elapsed: {time.time()-t0:.1f}s\n")
    stats(np.ones_like(crit), "OVERALL")
    stats(~crit, "ordinary frames")
    stats(crit, "critical frames")
    print("--- by stage index (m0/m1/...) ---")
    for s in sorted(set(sidx.tolist())):
        stats(sidx == s, f"stage m{s}")
    print("====================================\n")

    # A few sample episode trajectories: pred vs true across all frames
    print("Sample episodes (pred / true per frame):")
    ep_arr = np.array(all_ep_idx)
    for ep in sorted(set(all_ep_idx))[:3]:
        m = ep_arr == ep
        idx_order = np.argsort(np.array(all_frame)[m] + 100 * sidx[m])  # stage-major then frame
        ps = pred[m][idx_order]
        ts = true[m][idx_order]
        cs = sidx[m][idx_order]
        print(f"  episode {ep} (N_stages={all_n_stages[np.where(m)[0][0]]})")
        for j in range(len(ps)):
            print(f"    stage m{cs[j]:d}  fic={np.array(all_frame)[m][idx_order][j]:>2d}  "
                  f"pred={ps[j]:.4f}  true={ts[j]:.4f}  Δ={ps[j]-ts[j]:+.4f}")

    out_path = args.out or os.path.join(args.checkpoint, "eval_milestones.json")
    import json
    with open(out_path, "w") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "n_frames": len(pred),
            "n_episodes": args.max_episodes,
            "num_inference_steps": args.num_inference_steps,
            "overall": {"mse": float((err**2).mean()), "mae": float(np.abs(err).mean()),
                        "bias": float(err.mean())},
            "ordinary": {"mse": float((err[~crit]**2).mean()) if (~crit).any() else None,
                         "mae": float(np.abs(err[~crit]).mean()) if (~crit).any() else None},
            "critical": {"mse": float((err[crit]**2).mean()) if crit.any() else None,
                         "mae": float(np.abs(err[crit]).mean()) if crit.any() else None},
            "per_stage": {int(s): {"n": int((sidx == s).sum()),
                                   "mse": float((err[sidx == s]**2).mean()),
                                   "mae": float(np.abs(err[sidx == s]).mean())}
                          for s in sorted(set(sidx.tolist()))},
            "predictions": [
                {"ep": int(all_ep_idx[i]), "stage": int(all_stage_idx[i]),
                 "frame": int(all_frame[i]), "n_stages": int(all_n_stages[i]),
                 "pred": float(all_pred[i]), "true": float(all_true[i]),
                 "is_critical": bool(all_is_crit[i])}
                for i in range(len(all_pred))
            ],
        }, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
