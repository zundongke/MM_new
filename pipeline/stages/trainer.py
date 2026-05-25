"""Stage 3: ViVa trainer.

Thin subprocess wrapper around `accelerate launch train.py`. Takes a base
YAML config and applies key=value overrides from the pipeline config before
launching; writes the merged config to disk so the run is reproducible.

Config schema (under stage3_train):
    in:
      dataset_path:        str  (optional override)
      milestones_jsonl:    str  (optional, sets dataset.milestones_jsonl)
      subgoals_pt:         str|None (optional, sets dataset.subgoals_cache_path)
    base_viva_config: str    # path to existing config/train_viva-*.yaml
    overrides:               # arbitrary dotted-key overrides, merged onto base
      training.max_epochs: 1
      ...
    runtime:
      num_processes: int     (default 8)
      mixed_precision: str   (default "bf16")
      cuda_visible_devices: str (default "0,1,2,3,4,5,6,7")
      python: str            (default $VIVA_PYTHON)
    out:
      checkpoint_dir: str    # passed to train.py --checkpoint_dir
"""
from __future__ import annotations
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

from omegaconf import OmegaConf

logger = logging.getLogger("pipeline.stages.trainer")

_MM_VIVA = Path(__file__).resolve().parent.parent.parent
_TRAIN_PY = _MM_VIVA / "train.py"
_PY_DEFAULT = "/root/shock/conda_envs/viva/bin/python"
_ACCEL_DEFAULT = "/root/shock/conda_envs/viva/bin/accelerate"


def _apply_overrides(base_cfg, overrides: Mapping[str, Any]):
    """Apply dotted-key overrides on an OmegaConf config."""
    for dotted_key, value in (overrides or {}).items():
        OmegaConf.update(base_cfg, dotted_key, value, merge=True)
    return base_cfg


def run(cfg: Mapping[str, Any], *, force: bool = False) -> dict[str, str]:
    in_cfg = cfg.get("in", {})
    out_cfg = cfg["out"]
    runtime = cfg.get("runtime", {})

    base_cfg_path = cfg["base_viva_config"]
    base_cfg = OmegaConf.load(base_cfg_path)

    # implicit overrides from `in:`
    implicit = {}
    if in_cfg.get("milestones_jsonl"):
        implicit["dataset.milestones_jsonl"] = in_cfg["milestones_jsonl"]
    if in_cfg.get("subgoals_pt"):
        implicit["dataset.subgoals_cache_path"] = in_cfg["subgoals_pt"]
    if in_cfg.get("dataset_path"):
        # only valid for single-dataset configs (no `tasks` block)
        if "data_paths" in OmegaConf.to_container(base_cfg.dataset, resolve=True):
            implicit["dataset.data_paths"] = [in_cfg["dataset_path"]]

    base_cfg = _apply_overrides(base_cfg, {**implicit, **cfg.get("overrides", {})})

    ckpt_dir = out_cfg["checkpoint_dir"]
    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
    # also store the merged config alongside checkpoints for reproducibility
    merged_cfg_path = Path(ckpt_dir) / "_merged_config.yaml"
    OmegaConf.save(base_cfg, merged_cfg_path)
    logger.info(f"wrote merged config → {merged_cfg_path}")

    if force:
        logger.warning("force=True: training does NOT auto-truncate ckpt_dir; "
                       "delete existing checkpoint_step_* dirs manually if needed.")

    npr = int(runtime.get("num_processes", 8))
    mp = runtime.get("mixed_precision", "bf16")
    cvd = runtime.get("cuda_visible_devices", "0,1,2,3,4,5,6,7")
    py = runtime.get("python", os.environ.get("VIVA_PYTHON", _PY_DEFAULT))
    accel = runtime.get("accelerate_bin", _ACCEL_DEFAULT)

    argv = [accel, "launch",
            "--num_processes", str(npr),
            "--mixed_precision", mp,
            str(_TRAIN_PY),
            "--config", str(merged_cfg_path),
            "--checkpoint_dir", str(ckpt_dir)]

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cvd
    env["PYTHONUNBUFFERED"] = "1"

    logger.info(f"CUDA_VISIBLE_DEVICES={cvd}  cmd: {' '.join(argv)}")
    proc = subprocess.run(argv, env=env, check=False, cwd=str(_MM_VIVA))
    if proc.returncode != 0:
        raise RuntimeError(f"train.py exited with code {proc.returncode}")
    logger.info(f"training done; checkpoint dir: {ckpt_dir}")
    return {"checkpoint_dir": str(ckpt_dir)}
