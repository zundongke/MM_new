"""Stage 1: VLM (Qwen-VL-Plus) milestone labeler.

Thin subprocess wrapper around MM/ViVa/extract_milestones_v2.py. The inner
script already supports resume (writes JSONL incrementally, skips already-done
episode_idx on re-run), so the only thing we add is:
  * config-driven argument assembly
  * a single output-path contract (returned via the standard run() API)
  * a clear log header so pipeline.runner output is grep-able

Config schema (under stage1_vlm in the pipeline YAML):
    in:
      dataset_path: str         # path to lerobot dataset (must have data/chunk-000)
      task_instruction: str     # natural-language instruction passed to the VLM
    params:
      num_frames_per_video: int (default 12)
      workers: int             (default 4)
      max_episodes: int|None   (default None)
      ep_offset: int           (default 0)
      api_key_env: str         (default "DASHSCOPE_API_KEY")
    out:
      milestones_jsonl: str    # the JSONL the script will write/append
"""
from __future__ import annotations
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger("pipeline.stages.vlm_labeler")

_MM_VIVA = Path(__file__).resolve().parent.parent.parent   # MM/ViVa root
_EXTRACT_SCRIPT = _MM_VIVA / "extract_milestones_v2.py"
_PY = os.environ.get("VIVA_PYTHON", "/root/shock/conda_envs/viva/bin/python")


def run(cfg: Mapping[str, Any], *, force: bool = False) -> dict[str, str]:
    in_cfg = cfg["in"]; out_cfg = cfg["out"]; params = cfg.get("params", {})
    api_key_env = cfg.get("api", {}).get("key_env", "DASHSCOPE_API_KEY")

    dataset_path = in_cfg["dataset_path"]
    task = in_cfg["task_instruction"]
    out_jsonl = out_cfg["milestones_jsonl"]
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)

    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise RuntimeError(f"env var {api_key_env} is not set")
    if not _EXTRACT_SCRIPT.exists():
        raise FileNotFoundError(f"extract script not found: {_EXTRACT_SCRIPT}")

    if force and os.path.exists(out_jsonl):
        logger.info(f"force=True → truncating existing {out_jsonl}")
        Path(out_jsonl).unlink()

    argv = [
        _PY, str(_EXTRACT_SCRIPT),
        "--dataset_root", dataset_path,
        "--task", task,
        "--out", out_jsonl,
        "--num_frames", str(int(params.get("num_frames_per_video", 12))),
        "--workers", str(int(params.get("workers", 4))),
        "--ep_offset", str(int(params.get("ep_offset", 0))),
    ]
    if params.get("max_episodes") is not None:
        argv += ["--max_episodes", str(int(params["max_episodes"]))]

    env = dict(os.environ)
    env["DASHSCOPE_API_KEY"] = api_key   # script reads this name

    logger.info(f"running: {' '.join(argv)}")
    proc = subprocess.run(argv, env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"extract_milestones_v2 exited with code {proc.returncode}")
    if not os.path.exists(out_jsonl):
        raise RuntimeError(f"extract finished but {out_jsonl} not produced")

    n_lines = sum(1 for _ in open(out_jsonl))
    logger.info(f"wrote {out_jsonl}  ({n_lines} episodes)")
    return {"milestones_jsonl": out_jsonl}
