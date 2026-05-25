"""Pipeline runner. Walks stages in fixed order, skips stages whose output
already exists. Resolves ${...} interpolations in the YAML (OmegaConf).

Usage:
    python -m pipeline.runner --config pipeline/configs/pipeline_taska.yaml
    python -m pipeline.runner --config <YAML> --force-stage 2     # re-run Stage 2
    python -m pipeline.runner --config <YAML> --only 1            # run only Stage 1
"""
import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Optional

from omegaconf import OmegaConf

# Make MM/ViVa importable when running as a script
_MM_VIVA_ROOT = Path(__file__).resolve().parent.parent
if str(_MM_VIVA_ROOT) not in sys.path:
    sys.path.insert(0, str(_MM_VIVA_ROOT))

from pipeline.stages import vlm_labeler, sub_goal_predictor, trainer

logger = logging.getLogger("pipeline.runner")

# Fixed stage order. Each entry: (stage_idx, name, module, cfg_subkey).
STAGES = [
    (1, "vlm_labeler",        vlm_labeler,        "stage1_vlm"),
    (2, "sub_goal_predictor", sub_goal_predictor, "stage2_subgoal"),
    (3, "trainer",            trainer,            "stage3_train"),
]


def _resolve_out_paths(stage_cfg: dict) -> list[str]:
    """Recursively collect string values under `stage_cfg.out` (or under a
    top-level `out` field)."""
    out_node = stage_cfg.get("out") or stage_cfg.get("out_checkpoint_dir")
    if out_node is None:
        return []
    if isinstance(out_node, str):
        return [out_node]
    if isinstance(out_node, dict):
        return [v for v in out_node.values() if isinstance(v, str)]
    return []


def _stage_outputs_exist(stage_cfg: dict) -> bool:
    """Idempotency check. True if EVERY declared output path already exists."""
    paths = _resolve_out_paths(stage_cfg)
    if not paths:
        return False
    return all(os.path.exists(p) for p in paths)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="MM/ViVa pipeline runner")
    ap.add_argument("--config", required=True, type=str)
    ap.add_argument("--force-stage", type=int, action="append", default=[],
                    help="Force re-run a stage (1, 2, or 3). May be repeated.")
    ap.add_argument("--only", type=int, action="append", default=[],
                    help="Run only the listed stage indices. May be repeated.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print plan, don't execute.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper()),
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = OmegaConf.load(args.config)
    cfg_plain = OmegaConf.to_container(cfg, resolve=True)
    logger.info(f"loaded config: {args.config}")

    plan = []
    for idx, name, module, key in STAGES:
        if args.only and idx not in args.only:
            continue
        sub = cfg_plain.get(key, {})
        if not sub or sub.get("enabled", True) is False:
            plan.append((idx, name, "disabled", None))
            continue
        force_this = (idx in args.force_stage) or bool(sub.get("force", False))
        if not force_this and _stage_outputs_exist(sub):
            plan.append((idx, name, "skip-output-exists", None))
            continue
        plan.append((idx, name, "run", module))

    logger.info("plan:")
    for idx, name, action, _ in plan:
        logger.info(f"  stage {idx} {name:25s} → {action}")

    if args.dry_run:
        return 0

    artifacts: dict[str, str] = {}
    for idx, name, action, module in plan:
        if action != "run":
            continue
        logger.info(f"=== running stage {idx}: {name} ===")
        sub_cfg = cfg_plain[STAGES[idx-1][3]]
        out = module.run(sub_cfg, force=(idx in args.force_stage))
        for k, v in (out or {}).items():
            artifacts[f"stage{idx}.{k}"] = v
        logger.info(f"=== stage {idx} produced: {out} ===")
    logger.info("all done. artifacts:")
    for k, v in artifacts.items():
        logger.info(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
