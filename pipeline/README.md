# MM/ViVa pipeline

Three-stage pipeline that wraps the existing sub-modules:

```
Stage 1: VLM labeler           ← extract_milestones_v2.py (Qwen-VL via DashScope)
        ↓ milestones.jsonl
Stage 2: sub-goal predictor    ← cosmos-predict-2B (frozen, FSDP, 8 GPU)
        ↓ subgoals.pt          (VAE-encoded predicted milestone latents)
Stage 3: ViVa trainer          ← train.py (accelerate, 8 GPU)
        ↓ checkpoint_step_*
```

Each stage is **idempotent**: if its declared `out:` already exists, the
runner skips it. Force re-run with `--force-stage N`.

## Files

```
pipeline/
├── __init__.py
├── runner.py                  # entry point
├── stages/
│   ├── vlm_labeler.py         # Stage 1
│   ├── sub_goal_predictor.py  # Stage 2
│   └── trainer.py             # Stage 3
├── configs/
│   └── pipeline_taska.yaml    # full Task_A pipeline
└── captions/
    └── taska.yaml             # caption templates for Stage 2
```

## Usage

```bash
# Full pipeline (any completed stages will be skipped):
python -m pipeline.runner --config pipeline/configs/pipeline_taska.yaml

# Only Stage 1:
python -m pipeline.runner --config pipeline/configs/pipeline_taska.yaml --only 1

# Force re-run Stage 2 (e.g. after upgrading the cosmos checkpoint):
python -m pipeline.runner --config pipeline/configs/pipeline_taska.yaml --force-stage 2

# Dry run (show plan, don't execute):
python -m pipeline.runner --config pipeline/configs/pipeline_taska.yaml --dry-run
```

## Required env

| stage | requirement |
|---|---|
| 1 | `DASHSCOPE_API_KEY` |
| 2 | `COSMOS_PYTHON` (optional, defaults to ViVa's venv); 8 free GPUs |
| 3 | 8 free GPUs |

## Convention: cosmos-predict is path-imported, NOT vendored

Stage 2 imports cosmos via `subprocess` against `examples/inference.py` at
`/vePFS-East/comp_robot/zundong/cosmos-predict2.5/`. To upgrade cosmos, update
that repo independently — no copy lives in MM/ViVa.

## Status

| stage | status | notes |
|---|---|---|
| 1 — VLM labeler | **done** (wrapper) | uses existing `extract_milestones_v2.py` |
| 2 — sub-goal predictor | **done** (wrapper) | needs end-to-end smoke test on a tiny stride |
| 3 — ViVa trainer | **done** (wrapper) | uses existing `train.py` + overrides |
| viva_dataset.py | **done** | new `subgoals_cache_path` kwarg; surfaces `subgoal_latent` + `has_subgoal` per sample |
| viva_model.py | **TODO** | needs to consume `subgoal_latent` as supervision target for the future_state slot (currently the subgoal is loaded but unused) |
| smoke test | **TODO** | run with `target_frame_stride=200` to verify all 3 stages produce expected outputs in ~30 min |
