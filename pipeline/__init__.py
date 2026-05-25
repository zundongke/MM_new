"""MM/ViVa 3-stage pipeline: VLM labeler → cosmos sub-goal predictor → ViVa trainer.

Each stage is a module under `pipeline.stages` exposing `run(cfg, force=False)`.
The runner (`python -m pipeline.runner --config <YAML>`) walks the stages in
order and skips any whose declared output already exists.
"""
