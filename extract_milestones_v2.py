"""Re-label ALOHA episodes via Qwen-VL-Plus (DashScope), with MULTI-CRITICAL
phases per stage.

Same overall flow as extract_milestones_aloha.py but the prompt asks the VLM
for stages + multiple critical_phases per stage, and the parser writes JSONL
rows in the multi_critical schema expected by viva_dataset.py.

Set DASHSCOPE_API_KEY (or pass --api_key) before running.
"""
import argparse, base64, io, json, logging, os, re, sys, time, glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import requests
import torchvision
from PIL import Image

ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
MODEL = os.environ.get("QWEN_VL_MODEL", "qwen-vl-plus")

logger = logging.getLogger("vl-v2")
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")

SYSTEM_PROMPT = """\
You are a video annotator for robot manipulation episodes.  You see N frames
sampled evenly across one episode (0-indexed), plus a task instruction that
decomposes into ordered sub-goals.  Return TWO kinds of labels:

(A) STAGES — one per sub-goal, in chronological order:
      • start_frame_in_sample  (int 0..N-1)
      • label                  (short verb phrase)

(B) CRITICAL PHASES within each stage — ONE OR MORE per stage.  A critical
    phase is a contiguous frame window during PRECISION manipulation:
    last gripper contact, fine positioning, placement, button press, etc.
    Each critical phase:
      • start_frame_in_sample  (int)
      • end_frame_in_sample    (int, inclusive ≥ start)

Rules:
  - First stage starts at frame 0.
  - Stages strictly ordered (start_frame_in_sample increasing).
  - Each stage has ≥ 1 critical phase, located within
    [stage_i_start, stage_{i+1}_start)  (or [stage_last_start, N) for the last).
  - Critical phases within a stage are also strictly ordered.
  - Typical: 3–5 stages, 1–3 critical phases per stage.

Respond with ONLY a JSON object:
  {"stages": [
    {"start_frame_in_sample": <int>, "label": "<short>",
     "critical_phases": [{"start_frame_in_sample": <int>, "end_frame_in_sample": <int>}, ...]},
    ...
  ]}
"""

TASK_INSTRUCTIONS = {
    "aloha_static_towel":  "Fold a white towel: grasp the corner, fold it in half, then place it flat on the table.",
    "aloha_static_candy":  "Pick up the candy and place it into the small container on the table.",
    "aloha_static_coffee": "Place the coffee capsule into the machine, then place the cup on the tray, then press the buttons.",
}


def encode_pil(img: Image.Image, max_size=224, quality=70) -> str:
    img = img.convert("RGB")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def sample_frames(dataset_root: str, ep_idx: int, num: int):
    mp4 = f"{dataset_root}/videos/chunk-000/observation.images.cam_high/episode_{ep_idx:06d}.mp4"
    if not os.path.exists(mp4):
        return None, None, 0
    arr, _, _ = torchvision.io.read_video(mp4, pts_unit="sec")
    arr = arr.numpy()
    T = len(arr)
    idx = np.linspace(0, T - 1, num=num).astype(int)
    pil = [Image.fromarray(arr[i]) for i in idx]
    return idx, pil, T


def call_qwen_vl(task: str, frames, api_key: str, retries=3, timeout=180):
    image_urls = [encode_pil(im) for im in frames]
    user = [{"type": "text", "text": f"Task: {task}\nFrames (0..{len(frames)-1} in chronological order):"}]
    for i, url in enumerate(image_urls):
        user.append({"type": "text", "text": f"Frame {i}:"})
        user.append({"type": "image_url", "image_url": {"url": url}})
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.post(ENDPOINT, json=payload, headers=headers, timeout=timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            obj = json.loads(content)
            stages = obj.get("stages") or obj.get("milestones") or []
            if isinstance(stages, list) and 1 <= len(stages) <= 8:
                return stages
            last_err = f"bad shape: {str(stages)[:160]}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"qwen-vl failed after {retries}: {last_err}")


def to_abs(stages, sample_idx, T):
    """Convert sample-frame ints → absolute episode-frame milestones."""
    stages = sorted([s for s in stages if "start_frame_in_sample" in s],
                    key=lambda s: int(s["start_frame_in_sample"]))
    if not stages: return None
    stages[0]["start_frame_in_sample"] = 0
    sample_idx = list(map(int, sample_idx))
    n_sample = len(sample_idx)
    milestones = []
    for i, st in enumerate(stages):
        s_in = max(0, min(n_sample - 1, int(st["start_frame_in_sample"])))
        s_abs = sample_idx[s_in]
        next_s_in = (int(stages[i + 1]["start_frame_in_sample"]) if i + 1 < len(stages) else n_sample)
        next_s_abs = sample_idx[next_s_in - 1] + 1 if next_s_in >= 1 else T
        next_s_abs = min(next_s_abs, T)
        cws_abs = []
        for cp in st.get("critical_phases") or st.get("critical_windows") or []:
            try:
                if isinstance(cp, dict):
                    cs = int(cp.get("start_frame_in_sample", cp.get("start", -1)))
                    ce = int(cp.get("end_frame_in_sample",   cp.get("end",   -1)))
                else:
                    cs, ce = int(cp[0]), int(cp[1])
                if 0 <= cs <= ce < n_sample:
                    cs_abs = sample_idx[cs]
                    ce_abs = min(sample_idx[ce] + 1, T)
                    cs_abs = max(cs_abs, s_abs + 1)
                    ce_abs = min(ce_abs, next_s_abs)
                    if ce_abs > cs_abs:
                        cws_abs.append([cs_abs, ce_abs])
            except Exception:
                continue
        if not cws_abs:                      # synthesize one if VLM missed
            ce = next_s_abs
            cs = max(s_abs + 1, ce - max(8, (ce - s_abs) // 8))
            cws_abs = [[cs, ce]]
        milestones.append({
            "start_frame":     int(s_abs),
            "critical_frame":  int(cws_abs[0][0]),
            "label":           str(st.get("label", "")).strip(),
            "critical_windows": cws_abs,
        })
    return milestones


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_frames", type=int, default=12)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--ep_offset", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--api_key", default=None)
    args = ap.parse_args()

    api_key = args.api_key or os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not set")

    files = sorted(glob.glob(f"{args.dataset_root}/data/chunk-000/*.parquet"))
    if args.max_episodes: files = files[:args.max_episodes]
    logger.info(f"episodes to label: {len(files)}  (output → {args.out})")

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try: done.add(json.loads(line)["episode_idx"])
            except Exception: pass
        logger.info(f"resume: {len(done)} already done")

    def work(ep_local):
        ep_id = ep_local + args.ep_offset
        if ep_id in done: return None, "skip"
        sample_idx, frames, T = sample_frames(args.dataset_root, ep_local, args.num_frames)
        if not frames: return ep_id, "no_video"
        try:
            stages = call_qwen_vl(args.task, frames, api_key)
            ms = to_abs(stages, sample_idx, T)
            if not ms: return ep_id, "parse_fail"
            row = {"episode_idx": ep_id, "n_frames": int(T),
                   "num_milestones": len(ms), "milestones": ms}
            return row, "ok"
        except Exception as e:
            return ep_id, f"err:{type(e).__name__}"

    t0 = time.time()
    out_handle = open(args.out, "a")
    n_ok = n_skip = n_err = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, i): i for i in range(len(files))}
        for fi in as_completed(futs):
            res, status = fi.result()
            if status == "ok":
                out_handle.write(json.dumps(res) + "\n"); out_handle.flush()
                n_ok += 1
            elif status == "skip":
                n_skip += 1
            else:
                n_err += 1
                logger.warning(f"ep_local {futs[fi]}: {status}")
            if (n_ok + n_skip + n_err) % 5 == 0 or (n_ok + n_skip + n_err) == len(files):
                elapsed = time.time() - t0
                logger.info(f"  ok={n_ok}  skip={n_skip}  err={n_err}  elapsed={elapsed:.0f}s")
    out_handle.close()
    logger.info(f"done: {n_ok} new rows  ({time.time()-t0:.0f}s) → {args.out}")


if __name__ == "__main__":
    main()
