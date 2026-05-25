"""Quantitative eval of MM/ViVa V1ms / V2md / V3fd checkpoints on aloha-coffee.

For each (episode, frame) at the configured stride, run predict_value, compare
to the staged-GT value the model was trained against (from the same VivaDataset
+ value_design), report MSE / MAE overall and by region (ordinary vs critical
frames, per stage index).

Each model is evaluated against ITS OWN training GT signal (future_state_rule
in its config), so the numbers compare fit-quality across recipes, not
cross-recipe transfer.
"""
import argparse, json, logging, os, sys, time
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
from viva_model import VivaModel
from viva_dataset import VivaDataset

os.environ.setdefault("HF_HUB_OFFLINE", "1")
log = logging.getLogger("eval3")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def load_model(ckpt_dir, config, device):
    from safetensors.torch import load_file
    model = VivaModel(config)
    sd = load_file(os.path.join(ckpt_dir, "model.safetensors"))
    if any(k.startswith("module.") for k in sd):
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval()


def classify_frame(fi, ep_len, dataset):
    """Mirror VivaDataset._compute_value's stage/critical bookkeeping.
    Returns (stage_idx ∈ [0..N-1], is_critical: bool, frame_in_clip: int).
    """
    N = dataset.num_stages
    T1 = dataset.t1
    T2 = dataset.t2
    stage_len = T1 + T2
    clip_total = N * stage_len
    if ep_len < clip_total:
        # short episode — treat whole thing as stage 0 ordinary
        return 0, False, fi
    # uniformly anchor the clip to the start (training samples at random offsets, but
    # for eval we walk from start of episode)
    rel = fi
    if rel >= clip_total:
        return N - 1, True, stage_len - 1
    stage_idx = rel // stage_len
    pos = rel - stage_idx * stage_len
    is_critical = pos >= T1
    return int(stage_idx), bool(is_critical), int(pos)


def evaluate(checkpoint, config_path, device, stride, n_inference_steps,
             max_episodes, out_npz, out_json):
    cfg = OmegaConf.load(config_path)
    model = load_model(checkpoint, cfg, device)
    dtype = next(model.parameters()).dtype

    t5 = torch.load(cfg.dataset.t5_embedding_path, map_location="cpu")
    t5_b = t5.unsqueeze(0).to(device, dtype)

    vd = cfg.dataset.value_design
    vd_dict = dict(
        num_stages=int(vd.num_stages),
        ordinary_steps=int(vd.ordinary_steps),
        critical_steps=int(vd.critical_steps),
        v_stage=float(vd.v_stage),
        future_state_rule=str(vd.future_state_rule),
        multi_critical=bool(vd.get('multi_critical', False)),
    )
    log.info(f"value_design = {vd_dict}")

    ds = VivaDataset(
        data_paths=list(cfg.dataset.data_paths),
        video_height=cfg.common.video_height,
        video_width=cfg.common.video_width,
        future_offset=int(cfg.dataset.get('future_offset', 50)),
        value_design=vd_dict,
    )

    sub_lens = ds._subdataset_episode_lengths[0]
    n_ep = len(sub_lens)
    if max_episodes is not None and max_episodes < n_ep:
        ep_indices = list(range(0, n_ep, max(1, n_ep // max_episodes)))[:max_episodes]
    else:
        ep_indices = list(range(n_ep))
    log.info(f"Evaluating {len(ep_indices)} episodes (stride={stride}, steps={n_inference_steps})")

    preds, gts, stage_idxs, is_crits, ep_arr, frame_arr = [], [], [], [], [], []
    t0 = time.time()
    seen = 0
    for ei, ep in enumerate(ep_indices):
        ep_len = int(sub_lens[ep])
        global_start = int(sum(sub_lens[:ep]))
        frame_idxs = list(range(0, ep_len, stride))
        for fi in frame_idxs:
            sample = ds.lerobot_dataset[global_start + fi]
            state = ds._load_state(sample)
            ch = ds._process_image(sample["observation.images.cam_high"])
            cl = ds._process_image(sample["observation.images.cam_left_wrist"])
            cr = ds._process_image(sample["observation.images.cam_right_wrist"])
            with torch.no_grad():
                out = model.predict_value(
                    state.unsqueeze(0).to(device, dtype),
                    cl.unsqueeze(0).to(device, dtype),
                    cr.unsqueeze(0).to(device, dtype),
                    ch.unsqueeze(0).to(device, dtype),
                    t5_b, num_inference_steps=n_inference_steps,
                )
            pred = float(out["value"][0].float().item())
            gt, _ = ds._compute_value(fi, ep_len, ep)
            s_idx, is_crit, _pic = classify_frame(fi, ep_len, ds)
            preds.append(pred); gts.append(gt)
            stage_idxs.append(s_idx); is_crits.append(is_crit)
            ep_arr.append(ep); frame_arr.append(fi)
            seen += 1
        if (ei + 1) % 5 == 0 or ei + 1 == len(ep_indices):
            rate = (time.time() - t0) / seen
            remaining = sum(len(range(0, int(sub_lens[e]), stride)) for e in ep_indices[ei+1:])
            log.info(f"  ep {ei+1}/{len(ep_indices)}  seen {seen}  {rate:.2f}s/frame  ETA {rate*remaining/60:.1f}min")
    pred = np.array(preds); gt = np.array(gts)
    err = pred - gt
    crit = np.array(is_crits); sidx = np.array(stage_idxs)

    def metric(mask):
        if mask.sum() == 0: return None
        e = err[mask]
        return dict(n=int(mask.sum()),
                    mse=float((e**2).mean()),
                    mae=float(np.abs(e).mean()),
                    bias=float(e.mean()))
    summary = dict(
        checkpoint=checkpoint, config=config_path, value_design=vd_dict,
        n_frames=int(len(pred)), elapsed_sec=time.time() - t0,
        overall=metric(np.ones_like(crit, dtype=bool)),
        ordinary=metric(~crit),
        critical=metric(crit),
        by_stage={f"m{s}": metric(sidx == s) for s in sorted(set(sidx.tolist()))},
    )
    np.savez(out_npz, pred=pred, gt=gt, stage=sidx, is_critical=crit,
             ep=np.array(ep_arr), frame=np.array(frame_arr))
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"wrote {out_npz} and {out_json}")
    log.info(f"OVERALL  n={summary['overall']['n']}  MSE={summary['overall']['mse']:.5f}  "
             f"MAE={summary['overall']['mae']:.5f}  bias={summary['overall']['bias']:+.5f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--num_inference_steps", type=int, default=5)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()
    evaluate(args.checkpoint, args.config, args.device, args.stride,
             args.num_inference_steps, args.max_episodes,
             args.out_npz, args.out_json)


if __name__ == "__main__":
    main()
