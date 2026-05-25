"""
Extract per-episode milestone boundary frames from an ALOHA LeRobot dataset
using Qwen3-VL-Plus (DashScope OpenAI-compatible endpoint).

For each episode:
  1. sample N frames evenly across the episode
  2. base64-encode them and send with the task instruction to Qwen3-VL-Plus
  3. ask the model to identify the FRAME INDEX where each milestone begins
  4. cache result as one JSONL row keyed by (subdataset, episode_index)

Resumable — skips episodes already in the output file.

Run:
    export DASHSCOPE_API_KEY=sk-...
    python extract_milestones_aloha.py \
        --dataset_root /vePFS-East/.../lerobot/aloha_static_coffee \
        --task "Place the coffee capsule ..." \
        --num_frames 10 \
        --out data/exps/.../milestones_aloha_coffee.jsonl
"""

import argparse
import base64
import io
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s")

ENDPOINT = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
MODEL = os.environ.get("QWEN_VL_MODEL", "qwen-vl-plus")

SYSTEM_PROMPT = """\
You are a video annotator. You will receive N frames sampled evenly from a robot
manipulation episode, plus a task instruction that decomposes into ordered
sub-goals. For EACH milestone, identify TWO frame indices:

  • start_frame_in_sample : where the robot BEGINS the sub-goal
                            (e.g. starts moving toward / approaching the target)
  • critical_frame_in_sample : where the FINAL APPROACH begins — the short
                               window of careful/precise motion right before the
                               sub-goal is achieved (e.g. last contact, last
                               positioning, last button press). Must satisfy
                               start_frame_in_sample <= critical_frame_in_sample
                               < (next milestone's start_frame_in_sample).

Rules:
  - Frames are zero-indexed (0..N-1) in temporal order.
  - The first milestone always starts at frame 0.
  - Milestones strictly ordered (start_frame_in_sample increasing).
  - Number of milestones = number of sub-goals in the instruction (typically 3-7).
  - Omit a milestone if it never starts within these frames.

Respond with ONLY a JSON object of the form:
  {"milestones": [
    {"start_frame_in_sample": <int>, "critical_frame_in_sample": <int>, "label": "<short verb phrase>"},
    ...
  ]}
"""


def encode_pil_to_data_url(img: Image.Image, max_size: int = 224, quality: int = 70) -> str:
    img = img.convert("RGB")
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def call_qwen_vl(task: str, image_data_urls, api_key: str, retries: int = 3):
    user_content = [{"type": "text",
                     "text": f"Task instruction: {task}\n\n"
                             f"Frames (in temporal order, 0-indexed):"}]
    for i, url in enumerate(image_data_urls):
        user_content.append({"type": "text", "text": f"Frame {i}:"})
        user_content.append({"type": "image_url", "image_url": {"url": url}})

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(retries):
        try:
            r = requests.post(ENDPOINT, json=payload, headers=headers, timeout=180)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            obj = json.loads(content)
            ms = obj.get("milestones", [])
            if isinstance(ms, list) and 1 <= len(ms) <= 12:
                cleaned = []
                for m in ms:
                    if not isinstance(m, dict):
                        continue
                    if "start_frame_in_sample" not in m:
                        continue
                    s = int(m["start_frame_in_sample"])
                    # critical defaults to start if VLM omits it
                    c = int(m.get("critical_frame_in_sample", s))
                    if c < s:
                        c = s
                    cleaned.append({
                        "start_frame_in_sample": s,
                        "critical_frame_in_sample": c,
                        "label": str(m.get("label", "")).strip(),
                    })
                if cleaned:
                    return cleaned
            last_err = f"bad shape: {ms!r}"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"qwen failed after {retries}: {last_err}")


def sample_episode_frames(dataset_root: Path, episode_idx: int, num_frames: int,
                          camera_key: str = "observation.images.cam_high"):
    """
    Decode `num_frames` frames evenly from the given episode's mp4 (LeRobot layout).
    Returns (frame_indices, list_of_PIL_Images, total_frame_count).

    Uses pyav for AV1 software decoding (opencv's bundled ffmpeg lacks libdav1d
    enabled at runtime on this platform; decord trips a thread-unsafe stream
    detection on the same files).
    """
    import av
    vids = sorted((dataset_root / "videos").rglob(f"episode_{episode_idx:06d}.mp4"))
    cam_path = None
    for p in vids:
        if camera_key in str(p):
            cam_path = p
            break
    if cam_path is None:
        raise FileNotFoundError(f"no {camera_key} mp4 for episode {episode_idx}")

    container = av.open(str(cam_path))
    stream = container.streams.video[0]
    n = int(stream.frames) if stream.frames else 0
    if n <= 0:
        # Fall back to counting via duration*fps
        if stream.average_rate is not None and stream.duration is not None:
            n = int(round(float(stream.duration * stream.time_base) * float(stream.average_rate)))
    if n <= 0:
        # Last-resort: do a streaming pass to count frames (slow but correct)
        n = sum(1 for _ in container.decode(video=0))
        container.close()
        container = av.open(str(cam_path))
        stream = container.streams.video[0]

    if n < num_frames:
        target_idxs = list(range(n))
    else:
        target_idxs = np.linspace(0, n - 1, num_frames, dtype=int).tolist()
    target_set = set(target_idxs)

    frames_by_idx = {}
    for i, frame in enumerate(container.decode(video=0)):
        if i in target_set:
            frames_by_idx[i] = Image.fromarray(frame.to_ndarray(format="rgb24"))
            if len(frames_by_idx) == len(target_set):
                break
    container.close()
    if not frames_by_idx:
        raise RuntimeError(f"no frames decoded from {cam_path}")
    kept_idxs = sorted(frames_by_idx.keys())
    return kept_idxs, [frames_by_idx[i] for i in kept_idxs], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", required=True,
                    help="LeRobot dataset directory (contains data/, meta/, videos/)")
    ap.add_argument("--task", required=True, help="Task instruction text")
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--num_frames", type=int, default=10,
                    help="frames sampled per episode")
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--camera_key", default="observation.images.cam_high")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    api_key = os.environ.get("DASHSCOPE_API_KEY")
    if not api_key:
        sys.exit("DASHSCOPE_API_KEY not set in environment")

    root = Path(args.dataset_root)
    info = json.load(open(root / "meta" / "info.json"))
    total_episodes = info["total_episodes"]
    if args.max_episodes is not None:
        total_episodes = min(total_episodes, args.max_episodes)
    logger.info(f"Dataset: {root.name}, episodes to process: {total_episodes}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path):
            try:
                done.add(int(json.loads(line)["episode_idx"]))
            except Exception:
                pass
        logger.info(f"Resuming — {len(done)} episodes already done")

    todo = [e for e in range(total_episodes) if e not in done]
    logger.info(f"To process: {len(todo)} episodes ({args.workers} workers)")

    write_lock = __import__("threading").Lock()

    def worker(ep_idx):
        try:
            sample_idxs, frames, n_frames = sample_episode_frames(
                root, ep_idx, args.num_frames, args.camera_key)
            urls = [encode_pil_to_data_url(f) for f in frames]
            milestones = call_qwen_vl(args.task, urls, api_key)
            # Map sample-index milestones back to absolute frame indices
            abs_milestones = []
            for m in milestones:
                s = m["start_frame_in_sample"]
                c = m["critical_frame_in_sample"]
                if 0 <= s < len(sample_idxs):
                    c_clipped = min(max(c, s), len(sample_idxs) - 1)
                    abs_milestones.append({
                        "start_frame": int(sample_idxs[s]),
                        "critical_frame": int(sample_idxs[c_clipped]),
                        "label": m["label"],
                    })
            row = {
                "episode_idx": ep_idx,
                "n_frames": int(n_frames),
                "num_milestones": len(abs_milestones),
                "milestones": abs_milestones,
            }
            with write_lock:
                with open(out_path, "a") as f:
                    f.write(json.dumps(row) + "\n")
            return ep_idx, len(abs_milestones), None
        except Exception as e:
            return ep_idx, 0, f"{type(e).__name__}: {e}"

    t0 = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(worker, e): e for e in todo}
        for fut in as_completed(futs):
            ep, n_ms, err = fut.result()
            completed += 1
            elapsed = time.time() - t0
            if err:
                logger.warning(f"  ep {ep}: FAILED — {err}")
            else:
                logger.info(f"  ep {ep}: {n_ms} milestones  "
                            f"({completed}/{len(todo)} done, {elapsed:.1f}s)")

    logger.info(f"Done — wrote results to {out_path}")


if __name__ == "__main__":
    main()
