"""Single-episode K=10 inference for V1ms (or any MM/ViVa ckpt).

Runs predict_value at the same frame_idxs grid as MS5A's cached npz, so the
output can drop into the V1ms-vs-MS5A video as a matched-K comparison.
"""
import sys, os, argparse, time
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from omegaconf import OmegaConf
from viva_model import VivaModel
from viva_dataset import VivaDataset

MM = "/vePFS-East/comp_robot/zundong/MM/ViVa"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--t5", required=True)
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--num_inference_steps", type=int, default=10)
    ap.add_argument("--frame_stride", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()

    device = args.device; dtype = torch.bfloat16
    cfg = OmegaConf.load(args.config)
    # ensure wan paths absolute (legacy configs use relative)
    cfg_dir = os.path.dirname(os.path.abspath(args.config))
    proj_root = os.path.dirname(cfg_dir)
    for k in ("config_path", "checkpoint_path", "vae_path"):
        v = cfg.model.wan[k]
        if not os.path.isabs(v): cfg.model.wan[k] = os.path.join(proj_root, v)

    # dataset
    if hasattr(cfg.dataset, "value_design"):
        vd = cfg.dataset.value_design
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.future_offset),
                         value_design=dict(num_stages=int(vd.num_stages),
                                           ordinary_steps=int(vd.ordinary_steps),
                                           critical_steps=int(vd.critical_steps),
                                           v_stage=float(vd.v_stage),
                                           future_state_rule=str(vd.future_state_rule),
                                           multi_critical=bool(vd.get('multi_critical', False))),
                         milestones_jsonl=cfg.dataset.milestones_jsonl)
    else:
        ds = VivaDataset(data_paths=[COFFEE], video_height=cfg.common.video_height,
                         video_width=cfg.common.video_width,
                         future_offset=int(cfg.dataset.get('future_offset', 50)))

    # model
    from safetensors.torch import load_file
    model = VivaModel(cfg)
    sd = load_file(os.path.join(args.checkpoint, "model.safetensors"))
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model = model.to(device).eval()

    t5_b = torch.load(args.t5, map_location="cpu").unsqueeze(0).to(device, dtype)
    ep_len = int(ds._subdataset_episode_lengths[0][args.episode])
    global_start = int(sum(ds._subdataset_episode_lengths[0][:args.episode]))

    frame_idxs = list(range(0, ep_len, args.frame_stride))
    print(f"episode {args.episode}: ep_len={ep_len}, n_frames={len(frame_idxs)}, K={args.num_inference_steps}")

    preds = np.empty(len(frame_idxs), dtype=np.float32)
    t0 = time.time()
    for i, fi in enumerate(frame_idxs):
        sample = ds.lerobot_dataset[global_start + fi]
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
            out = model.predict_value(s.unsqueeze(0).to(device, dtype),
                                       cl.unsqueeze(0).to(device, dtype),
                                       cr.unsqueeze(0).to(device, dtype),
                                       ch.unsqueeze(0).to(device, dtype),
                                       t5_b, num_inference_steps=args.num_inference_steps)
        preds[i] = float(out["value"][0].float().item())
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            rate = elapsed / (i + 1)
            eta = rate * (len(frame_idxs) - i - 1)
            print(f"  [{i+1}/{len(frame_idxs)}] frame {fi:>4d}  pred={preds[i]:.3f}  {rate:.2f}s/frame  ETA {eta/60:.1f}min")
    np.savez(args.out_npz, frame_idxs=np.array(frame_idxs), preds=preds, ep_len=ep_len,
             K=args.num_inference_steps)
    print(f"saved {len(frame_idxs)} predictions → {args.out_npz}")


if __name__ == "__main__":
    main()
