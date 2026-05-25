"""Stage 2: sub-goal predictor.

Wraps cosmos-predict-2B's `examples/inference.py` to generate predicted
"milestone-window" clips (4 future frames) for each target frame of each
episode, then VAE-encodes those clips into latents and aggregates them into a
single `subgoals.pt` cache keyed by (ep_idx, frame_idx).

The cosmos repo is NOT vendored — we import via sys.path and shell out to its
inference entry point. Cosmos itself runs with FSDP on 8 GPUs.

Pipeline outline:
  (A) For every (ep, frame_t) we want a sub-goal for:
        - extract 5 condition frames ending at t from the source video
        - choose the caption for "current stage → next stage" from the
          milestones JSONL + caption_templates_yaml
        - write a temp .mp4 condition clip and add an entry to a batch JSON
          {input_video, prompt, output_video}
  (B) Subprocess: `python cosmos-predict/examples/inference.py -i batch.json
      --setup output_dir=<tmp>` (cosmos handles its own FSDP setup)
  (C) Post-process the generated MP4s:
        - read last 4 frames (predicted milestone window)
        - VAE-encode via Wan VAE (loaded once, GPU 0)
        - store latent in subgoals.pt as a dict[(ep,t)] -> tensor

Config schema (under stage2_subgoal):
  in:
    dataset_path: str
    milestones_jsonl: str            # from Stage 1
    cosmos_root: str                  # /vePFS-East/.../cosmos-predict2.5
    cosmos_ckpt_dir: str              # an iter_NNNNN dir under .outputs/cosmos_predict_v2p5/...
    caption_templates_yaml: str       # transition captions per task
  params:
    cond_frames: int (default 5)
    out_window: int  (default 4)
    target_frame_stride: int (default 50)   # sub-goals every N frames per episode
    cam_name: str (default "observation.images.cam_high")
    video_height: int (default 480)
    video_width:  int (default 640)
    vae_path: str (default ViVa's Wan2.2 VAE)
  runtime:
    cosmos_python: str (default $COSMOS_PYTHON)
    cuda_visible_devices: str (default "0,1,2,3,4,5,6,7")
  out:
    subgoals_pt: str
    log_jsonl:   str

NOTE: this stage is the most fragile in the pipeline. The cosmos repo's
inference API uses tyro + pydantic and has its own checkpoint-resolution
quirks. The wrapper handles the orchestration; the call into cosmos is a
single subprocess invocation so that ALL of cosmos's bookkeeping (FSDP init,
model loading, etc.) stays inside cosmos's process.
"""
from __future__ import annotations
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger("pipeline.stages.sub_goal_predictor")

_MM_VIVA = Path(__file__).resolve().parent.parent.parent


def _load_caption_templates(yaml_path: str) -> dict:
    """Returns {(stage_from, stage_to): caption} mapping. yaml structure:
        transitions:
          "0->1": "grasp the coffee capsule"
          "1->2": "place the capsule and grasp the cup"
          ...
    """
    from omegaconf import OmegaConf
    raw = OmegaConf.load(yaml_path)
    out = {}
    for k, v in raw.transitions.items():
        a, b = k.split("->")
        out[(int(a), int(b))] = str(v)
    return out


def _frame_to_stage(frame: int, stage_starts: list[int]) -> int:
    """Last start ≤ frame."""
    s = 0
    for i, ss in enumerate(stage_starts):
        if frame >= ss:
            s = i
        else:
            break
    return s


def _build_batch_jobs(in_cfg, params, captions, work_dir: Path) -> list[dict]:
    """Phase (A). For each target (ep, frame_t), extract a 5-frame cond MP4 and
    register an inference job. Returns the list of jobs."""
    import torchvision, imageio.v2 as imageio, numpy as np
    cond_frames = int(params.get("cond_frames", 5))
    stride      = int(params.get("target_frame_stride", 50))
    cam         = str(params.get("cam_name", "observation.images.cam_high"))
    H, W        = int(params.get("video_height", 480)), int(params.get("video_width", 640))
    ds_path     = in_cfg["dataset_path"]
    ms_rows     = [json.loads(l) for l in open(in_cfg["milestones_jsonl"])]

    cond_dir = work_dir / "cond_mp4"; cond_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = work_dir / "pred_mp4"; pred_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for row in ms_rows:
        ep = int(row["episode_idx"])
        T  = int(row["n_frames"])
        stage_starts = [int(m["start_frame"]) for m in row["milestones"]]
        n_stages = len(stage_starts)
        # source mp4 for this episode
        src_mp4 = f"{ds_path}/videos/chunk-000/{cam}/episode_{ep:06d}.mp4"
        if not os.path.exists(src_mp4):
            logger.warning(f"missing video for ep{ep}: {src_mp4}")
            continue
        # decode once
        frames, _, _ = torchvision.io.read_video(src_mp4, pts_unit="sec")
        frames = frames.numpy()
        # build a sub-goal job at every `stride`-th frame
        for t in range(0, T, stride):
            stage_now = _frame_to_stage(t, stage_starts)
            stage_next = min(stage_now + 1, n_stages - 1)
            if (stage_now, stage_next) not in captions:
                continue   # no caption for this transition (e.g., last stage)
            cap = captions[(stage_now, stage_next)]
            start = max(0, t - cond_frames + 1)
            end   = start + cond_frames
            if end > T: continue
            cond_clip = frames[start:end]      # (cond_frames, H, W, 3)
            cond_path = cond_dir / f"ep{ep:06d}_f{t:06d}.mp4"
            imageio.mimsave(cond_path, [im for im in cond_clip], fps=16)
            pred_path = pred_dir / f"ep{ep:06d}_f{t:06d}.mp4"
            jobs.append({"input_video": str(cond_path),
                         "prompt": cap,
                         "output_video": str(pred_path),
                         "_meta": {"ep": ep, "t": t, "stage_now": stage_now,
                                   "stage_next": stage_next}})
    return jobs


def _run_cosmos_batch(jobs: list[dict], cosmos_root: str, ckpt_dir: str,
                      cosmos_python: str, cuda_devices: str, work_dir: Path,
                      output_dir: Path):
    """Phase (B). Write batch input JSON and shell out to cosmos."""
    batch_json = work_dir / "batch_input.json"
    # cosmos format: list of dicts (drop our private _meta key)
    payload = [{k: v for k, v in j.items() if not k.startswith("_")} for j in jobs]
    with open(batch_json, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"wrote cosmos batch JSON ({len(payload)} jobs) → {batch_json}")

    inference_py = Path(cosmos_root) / "examples" / "inference.py"
    if not inference_py.exists():
        raise FileNotFoundError(f"cosmos inference entry point not found: {inference_py}")

    argv = [cosmos_python, str(inference_py),
            "-i", str(batch_json),
            "--setup.output-dir", str(output_dir),
            "--setup.checkpoint-dir", str(ckpt_dir)]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    env["PYTHONUNBUFFERED"] = "1"
    logger.info(f"cosmos cmd: {' '.join(argv)}")
    logger.info(f"  CUDA_VISIBLE_DEVICES={cuda_devices}")
    proc = subprocess.run(argv, env=env, cwd=cosmos_root, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"cosmos inference exited with code {proc.returncode}")


def _encode_outputs(jobs: list[dict], out_window: int, vae_path: str,
                    out_pt: str, log_jsonl: str):
    """Phase (C). VAE-encode the last `out_window` frames of each generated MP4,
    aggregate into one .pt cache."""
    import torch, torchvision, numpy as np
    sys.path.insert(0, str(_MM_VIVA))
    from wan_model import WanVideoModel
    # Lazy: build a minimal WanVideoModel just to get the VAE
    # (cheaper alternative would be to load only the VAE directly)
    logger.info(f"loading VAE from {vae_path}")
    # Use the standalone VAE loader from wan_model
    from wan.modules.vae2_2 import Wan2_2_VAE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae = Wan2_2_VAE(vae_pth=vae_path, device=device)

    subgoals = {}
    log_f = open(log_jsonl, "w")
    n_ok = n_miss = 0
    for j in jobs:
        meta = j["_meta"]; key = (int(meta["ep"]), int(meta["t"]))
        out_mp4 = j["output_video"]
        if not os.path.exists(out_mp4):
            n_miss += 1
            log_f.write(json.dumps({"key": list(key), "status": "missing",
                                    "mp4": out_mp4}) + "\n")
            continue
        frames, _, _ = torchvision.io.read_video(out_mp4, pts_unit="sec")
        frames = frames.numpy()
        if frames.shape[0] < out_window:
            n_miss += 1
            log_f.write(json.dumps({"key": list(key), "status": "short",
                                    "n_frames": int(frames.shape[0])}) + "\n")
            continue
        window = frames[-out_window:]  # (out_window, H, W, 3) uint8
        x = (window.astype(np.float32) / 255.0) * 2 - 1
        x = torch.from_numpy(x).permute(3, 0, 1, 2).unsqueeze(0).to(device)  # (1,3,T,H,W)
        with torch.no_grad():
            lat = vae.encode(x)            # (1, 48, T', H', W')
        subgoals[key] = lat.squeeze(0).to("cpu").to(torch.float16)
        n_ok += 1
        log_f.write(json.dumps({"key": list(key), "status": "ok",
                                "latent_shape": list(subgoals[key].shape)}) + "\n")
    log_f.close()

    torch.save(subgoals, out_pt)
    logger.info(f"encoded {n_ok} sub-goals  (missing {n_miss}) → {out_pt}")


def run(cfg: Mapping[str, Any], *, force: bool = False) -> dict[str, str]:
    in_cfg   = cfg["in"]
    params   = cfg.get("params", {})
    runtime  = cfg.get("runtime", {})
    out_cfg  = cfg["out"]
    out_pt   = out_cfg["subgoals_pt"]
    log_jsonl = out_cfg["log_jsonl"]
    Path(out_pt).parent.mkdir(parents=True, exist_ok=True)
    Path(log_jsonl).parent.mkdir(parents=True, exist_ok=True)

    if force and os.path.exists(out_pt):
        logger.info(f"force=True → removing {out_pt}")
        os.remove(out_pt)

    # Captions
    captions = _load_caption_templates(in_cfg["caption_templates_yaml"])
    logger.info(f"loaded {len(captions)} caption templates")

    # Working dir for cosmos cond/pred mp4s (persisted next to the .pt so we
    # can re-encode without re-inferring if needed)
    work_dir = Path(out_pt).with_suffix(".workdir"); work_dir.mkdir(exist_ok=True)
    logger.info(f"work dir: {work_dir}")

    # Phase A: batch jobs
    logger.info("phase A: building batch jobs (cond mp4 extraction) …")
    jobs = _build_batch_jobs(in_cfg, params, captions, work_dir)
    logger.info(f"  {len(jobs)} sub-goal jobs prepared")
    if not jobs:
        raise RuntimeError("no jobs prepared (check stride, captions, milestones)")

    # Phase B: cosmos inference
    cosmos_root = in_cfg["cosmos_root"]
    ckpt_dir    = in_cfg["cosmos_ckpt_dir"]
    cosmos_py   = runtime.get("cosmos_python",
                              os.environ.get("COSMOS_PYTHON",
                                             "/root/shock/conda_envs/viva/bin/python"))
    cvd = runtime.get("cuda_visible_devices", "0,1,2,3,4,5,6,7")
    pred_out_dir = work_dir / "pred_mp4"
    pred_out_dir.mkdir(exist_ok=True)
    logger.info("phase B: invoking cosmos-predict …")
    _run_cosmos_batch(jobs, cosmos_root, ckpt_dir, cosmos_py, cvd, work_dir,
                      pred_out_dir)

    # Phase C: encode predicted MP4s
    logger.info("phase C: VAE-encoding cosmos outputs …")
    vae_path = params.get("vae_path",
                          "/vePFS-East/comp_robot/zundong/ViVa/weights/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    out_window = int(params.get("out_window", 4))
    _encode_outputs(jobs, out_window, vae_path, out_pt, log_jsonl)

    return {"subgoals_pt": out_pt, "log_jsonl": log_jsonl}
