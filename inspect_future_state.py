"""
Inspect ours model's `future_state` head on coffee ep 0:
sample one ordinary + one critical frame per milestone, run predict_value,
and report ||ŷ_future − GT_v3|| vs ||ŷ_future − milestone_state|| (= v4 intent).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from viva_dataset import VivaDataset, compute_dataset_state_stats
from visualize_two_models_video import (
    _load_model_sharded,
    load_milestones_with_labels,
)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="data/exps/viva-AlohaCofMSv4-N3T9C4-0514.0700/checkpoint_step_4000")
    ap.add_argument("--config", default="config/train_repro_coffee_ms_v4.yaml")
    ap.add_argument("--milestones_jsonl",
                    default="data/exps/viva-AlohaCofMS-N3T9C4-0514.0217/milestones_aloha_coffee_v2.jsonl")
    ap.add_argument("--t5_path", default="/vePFS-East/comp_robot/zundong/ViVa_old/t5_coffee.pt")
    ap.add_argument("--data_path", default="/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    cfg = OmegaConf.load(args.config)

    # state stats from training data (coffee)
    state_stats = compute_dataset_state_stats([args.data_path])

    vd = cfg.dataset.get("value_design", {})
    value_design = {
        "num_stages": int(vd.get("num_stages", 1)),
        "ordinary_steps": int(vd.get("ordinary_steps", 1)),
        "critical_steps": int(vd.get("critical_steps", 1)),
        "v_stage": float(vd.get("v_stage", 1.0)),
    }
    ds = VivaDataset(
        data_paths=[args.data_path],
        video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        state_stats=state_stats,
        future_offset=int(getattr(cfg.dataset, "future_offset", 50)),
        value_design=value_design,
        milestones_jsonl=args.milestones_jsonl,
    )
    ep_lens = ds._subdataset_episode_lengths[0]
    ep_len = ep_lens[args.episode]
    global_start = sum(ep_lens[:args.episode])
    print(f"ep {args.episode} length = {ep_len}")

    # pick frames: ordinary midpoint + critical midpoint per milestone
    mss = load_milestones_with_labels(args.milestones_jsonl, args.episode)
    samples = []
    for i, (start, crit, label) in enumerate(mss):
        next_start = mss[i + 1][0] if i + 1 < len(mss) else ep_len
        ord_f = (start + crit) // 2
        crt_f = (crit + next_start) // 2
        per_stage_offset = max(next_start - crit, 1)
        stage_end_minus_1 = max(next_start - 1, 0)
        for f, phase in [(ord_f, "ordinary"), (crt_f, "critical")]:
            samples.append({
                "milestone": i + 1,
                "label": label,
                "phase": phase,
                "frame": f,
                "per_stage_offset": per_stage_offset,
                "v3_target_frame": min(f + per_stage_offset, ep_len - 1),
                "v4_target_frame": min(stage_end_minus_1, ep_len - 1),
            })

    # cache GT future_state for both targets (in unnormalized space — easier to read)
    state_min = ds.state_min.numpy()
    state_max = ds.state_max.numpy()
    def denorm(s_norm):
        # s_norm: [-1, 1] → real units
        return ((s_norm + 1) / 2) * (state_max - state_min) + state_min

    for s in samples:
        for key, frame_off in [("v3_state", "v3_target_frame"), ("v4_state", "v4_target_frame")]:
            sample_at = ds.lerobot_dataset[global_start + s[frame_off]]
            st = sample_at.get("observation.state")
            if isinstance(st, torch.Tensor):
                st_np = st.float().numpy()
            else:
                st_np = np.asarray(st, dtype=np.float32)
            s[key] = st_np  # raw units

    # load model
    print(f"\nloading model: {args.ckpt}")
    model = _load_model_sharded(args.ckpt, cfg, args.device)
    t5 = torch.load(args.t5_path, map_location="cpu", weights_only=False).to(args.device, dtype=model.dtype)

    # run predictions one frame at a time (only 6 frames — keep it simple)
    for s in samples:
        sample = ds[global_start + s["frame"]]
        cam_high = sample["cam_high"].unsqueeze(0).to(args.device, dtype=model.dtype)
        cam_left = sample["cam_left_wrist"].unsqueeze(0).to(args.device, dtype=model.dtype)
        cam_right = sample["cam_right_wrist"].unsqueeze(0).to(args.device, dtype=model.dtype)
        state = sample["state"].unsqueeze(0).to(args.device, dtype=model.dtype)
        t5_b = t5.unsqueeze(0)
        out = model.predict_value(
            state=state, cam_left_wrist=cam_left, cam_right_wrist=cam_right,
            cam_high=cam_high, t5_embeddings=t5_b,
            num_inference_steps=args.num_inference_steps,
        )
        fs_norm = out["future_state"][0].float().cpu().numpy()  # [-1, 1] normalized
        s["pred_state"] = denorm(fs_norm)
        s["value"] = float(out["value"][0])

    # report
    print("\n" + "=" * 88)
    print(f"{'milestone':<22} {'phase':<10} {'frame':<6} {'v3_target_fr':<13} "
          f"{'v4_target_fr':<13} {'ŷ value':<8} {'L2 v3':<8} {'L2 v4':<8}")
    print("-" * 88)
    for s in samples:
        l2_v3 = float(np.linalg.norm(s["pred_state"] - s["v3_state"]))
        l2_v4 = float(np.linalg.norm(s["pred_state"] - s["v4_state"]))
        print(f"M{s['milestone']}: {s['label']:<18} {s['phase']:<10} "
              f"{s['frame']:<6} {s['v3_target_frame']:<13} {s['v4_target_frame']:<13} "
              f"{s['value']:<8.3f} {l2_v3:<8.3f} {l2_v4:<8.3f}")

    print("\nLower L2 = predicted future_state is closer to that target.")
    print("If v4-L2 ≪ v3-L2 systematically, the model has learned the milestone-state target")
    print("(your hypothesis); if v3-L2 ≪ v4-L2, it learned the sliding target (the code's actual loss).")


if __name__ == "__main__":
    main()
