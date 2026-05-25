"""Re-label aloha tasks with LOCAL Qwen3-VL (no DashScope API).

For each episode in a lerobot ALOHA dataset:
  1. Sample N frames evenly from cam_high
  2. Prompt Qwen3-VL-4B-Instruct for (a) stages and (b) multi-critical phases
     within each stage.  Stages = sub-goal boundaries.  Critical phase =
     precision-manipulation moment (last gripper / placement contact).
  3. Convert sample-frame indices back to absolute episode-frame indices.
  4. Append a JSONL row in the multi_critical schema:
       {episode_idx, n_frames, num_milestones,
        milestones: [{start_frame, critical_frame, label,
                      critical_windows: [[s, e], ...]}]}
"""
import argparse, json, logging, os, re, sys, time, glob
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision

sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

logger = logging.getLogger("vl-label")
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")

SYSTEM_PROMPT = """\
You are a video annotator for robot manipulation episodes.  You see N frames
sampled evenly across one episode (0-indexed), plus a task instruction that
decomposes into ordered sub-goals.  You must return TWO kinds of labels:

(A) STAGES — one per sub-goal, in chronological order.  Each stage is defined
    by:
      • start_frame_in_sample  (int, 0..N-1)
      • label                  (short verb phrase, e.g. "grasp capsule")

(B) CRITICAL PHASES within each stage — one OR MORE per stage.  A critical
    phase is a contiguous frame window where the robot is in a
    PRECISION-MANIPULATION moment: last gripper contact, last positioning,
    placement, button press, etc.  Each critical phase is:
      • start_frame_in_sample  (int)
      • end_frame_in_sample    (int, inclusive ≥ start)

Rules:
  - First stage starts at frame 0.
  - Stages strictly ordered (start_frame_in_sample increasing).
  - Critical phases for stage i must lie within
    [stage_i_start, stage_{i+1}_start) (or [stage_i_start, N) for the last).
  - Number of stages = number of sub-goals in the instruction (typically 3–5).
  - Each stage has >= 1 critical phase.

Respond with ONLY a JSON object of the form:
  {"stages": [
     {"start_frame_in_sample": <int>, "label": "<short>",
      "critical_phases": [{"start_frame_in_sample": <int>, "end_frame_in_sample": <int>}, ...]},
     ...
  ]}
"""

TASKS = {
    "aloha_static_towel":  "Fold a white towel: pick it up, fold it in half, and place it neatly on the table.",
    "aloha_static_candy":  "Grasp the candy from the box and place it into the small container on the table.",
    "aloha_static_coffee": "Place the coffee capsule into the machine, then place the cup on the tray, then press the buttons.",
}


def sample_frames(dataset_root: str, ep_idx: int, num: int):
    mp4 = f"{dataset_root}/videos/chunk-000/observation.images.cam_high/episode_{ep_idx:06d}.mp4"
    if not os.path.exists(mp4):
        return [], None
    frames_t, _, _ = torchvision.io.read_video(mp4, pts_unit="sec")
    arr = frames_t.numpy()
    T = len(arr)
    idx = np.linspace(0, T - 1, num=num).astype(int)
    pil = [Image.fromarray(arr[i]).resize((224, 224), Image.LANCZOS) for i in idx]
    return idx, pil, T


def parse_response(txt: str, n_sample: int):
    """Extract {stages: [...]} from model output."""
    # find first JSON object
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m: return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    stages = obj.get("stages") or obj.get("milestones") or []
    if not isinstance(stages, list) or not stages: return None
    out = []
    for st in stages:
        if not isinstance(st, dict): continue
        s = int(st.get("start_frame_in_sample", -1))
        if s < 0 or s >= n_sample: continue
        cps = st.get("critical_phases") or st.get("critical_windows") or []
        cleaned_cps = []
        for cp in cps:
            if isinstance(cp, dict):
                cs = int(cp.get("start_frame_in_sample", cp.get("start", -1)))
                ce = int(cp.get("end_frame_in_sample",   cp.get("end",   -1)))
                if 0 <= cs <= ce < n_sample:
                    cleaned_cps.append((cs, ce))
            elif isinstance(cp, list) and len(cp) >= 2:
                cs, ce = int(cp[0]), int(cp[1])
                if 0 <= cs <= ce < n_sample:
                    cleaned_cps.append((cs, ce))
        out.append({"start_frame_in_sample": s,
                    "label": str(st.get("label", "")).strip(),
                    "critical_phases_in_sample": cleaned_cps})
    if not out: return None
    out.sort(key=lambda x: x["start_frame_in_sample"])
    out[0]["start_frame_in_sample"] = 0    # enforce first stage starts at 0
    return out


def map_to_absolute(stage_obj, sample_idx, n_frames):
    """Convert sample-frame indices to absolute episode-frame indices."""
    milestones = []
    sample_idx = list(map(int, sample_idx))
    for i, st in enumerate(stage_obj):
        s_in = st["start_frame_in_sample"]
        s_abs = sample_idx[s_in]
        # critical_frame_in_sample → take start of first critical phase, or stage_end - 1
        cps_abs = []
        for cs, ce in st["critical_phases_in_sample"]:
            cs_abs = sample_idx[cs]
            ce_abs = sample_idx[ce] + 1     # convert to exclusive end
            ce_abs = min(ce_abs, n_frames)
            if ce_abs > cs_abs:
                cps_abs.append([cs_abs, ce_abs])
        # critical_frame: start of first critical phase (defines ord→crit boundary)
        if cps_abs:
            crit_frame = cps_abs[0][0]
        else:
            # synthesize one cw at the very end of the stage
            next_start = (sample_idx[stage_obj[i + 1]["start_frame_in_sample"]]
                          if i + 1 < len(stage_obj) else n_frames)
            ce = next_start
            cs = max(s_abs + 1, ce - max(8, (ce - s_abs) // 8))
            crit_frame = cs
            cps_abs = [[cs, ce]]
        milestones.append({
            "start_frame":    int(s_abs),
            "critical_frame": int(crit_frame),
            "label":          st["label"],
            "critical_windows": cps_abs,
        })
    return milestones


@torch.no_grad()
def annotate_one(model, processor, task: str, frames, max_new=512):
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user",   "content": (
            [{"type": "text", "text": f"Task: {task}\nFrames (0..{len(frames)-1} in chronological order):"}]
            + [{"type": "image", "image": im} for im in frames]
        )},
    ]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img, vid, vk = process_vision_info(msgs, return_video_kwargs=True)
    inp = processor(text=[text], images=img, videos=vid, padding=True,
                    return_tensors="pt", **vk).to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    gen = out[0, inp["input_ids"].shape[-1]:]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--task", required=True, help="Task instruction in plain English")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--num_frames", type=int, default=10)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--ep_offset", type=int, default=0,
                    help="Add this offset to episode_idx in the output JSONL")
    ap.add_argument("--model_dir", default="/root/shock/.CACHE/hf_cache/models/Qwen3-VL-4B-Instruct",
                    help="Path to local Qwen3-VL model snapshot")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # resolve model dir
    if not os.path.exists(args.model_dir):
        cands = glob.glob("/root/shock/.CACHE/hf_cache/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/*/")
        if cands: args.model_dir = cands[0]
        else: raise FileNotFoundError("Qwen3-VL-4B local snapshot not found")
    logger.info(f"loading {args.model_dir}")
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="auto", trust_remote_code=True).eval()

    files = sorted(glob.glob(f"{args.dataset_root}/data/chunk-000/*.parquet"))
    if args.max_episodes:
        files = files[:args.max_episodes]
    logger.info(f"episodes: {len(files)}")

    done_keys = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try: done_keys.add(json.loads(line)["episode_idx"])
            except Exception: pass
        logger.info(f"resume: {len(done_keys)} already labelled")

    t0 = time.time()
    out_handle = open(args.out, "a")
    for ep_local, f in enumerate(files):
        ep_id = ep_local + args.ep_offset
        if ep_id in done_keys: continue
        sample_idx, frames, T = sample_frames(args.dataset_root, ep_local, args.num_frames)
        if not frames: continue
        try:
            txt = annotate_one(model, processor, args.task, frames)
            stages = parse_response(txt, args.num_frames)
            if stages is None:
                logger.warning(f"ep {ep_local}: parse failed; raw={txt[:140]!r}")
                continue
            milestones = map_to_absolute(stages, sample_idx, T)
            row = {"episode_idx": ep_id, "n_frames": int(T),
                   "num_milestones": len(milestones), "milestones": milestones}
            out_handle.write(json.dumps(row) + "\n"); out_handle.flush()
            if (ep_local + 1) % 5 == 0 or ep_local + 1 == len(files):
                elapsed = time.time() - t0
                logger.info(f"  [{ep_local+1}/{len(files)}]  N={len(milestones)}  cws_total={sum(len(m['critical_windows']) for m in milestones)}  {elapsed:.0f}s")
        except Exception as e:
            logger.warning(f"ep {ep_local}: {e}")
    out_handle.close()
    logger.info(f"done → {args.out}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
