# Similarity training pipeline

*Project: ViVa-MM / aloha_static_coffee.  Generated 2026-05-20.*

A focused introduction to the standalone similarity module: what it is,
what it learns, how training works, and how it ties into the rest of the
project.

---

## 1. What the module is

A **standalone** module (no WAN, no diffusion) that learns to score the cosine
similarity between a *milestone image* (a single video frame at
`stage_end - 1`) and a *14-D proprio state*. Files:

- `similarity_model.py` (~150 lines) — the model
- `train_similarity.py` (~212 lines) — single-GPU plain-PyTorch trainer (no `accelerate`)
- `config/train_similarity_aloha_coffee_v2.yaml` — latest config
- `docs/similarity_pipeline.pdf` — design doc

### Architecture (`SimilarityModule`)

```
ImageEncoder(3,H,W)  → 4× Conv-GN-GELU (32 → 64 → 128 → 128) → AdaptiveAvgPool → Linear(128) → L2-norm
StateEncoder(14)     → 3-layer MLP (14 → 128 → 128 → 128) → L2-norm
similarity(I,S)      = e_I · e_S                # cosine since both are unit-normed
```

So `sim ∈ [-1, 1]`. Tiny model — well under 5 M params.

---

## 2. What it learns (3 terms, per active frame)

The dataset (`VivaDataset`) provides each sample with: `milestone_image`
(cam_high at `stage_end - 1`), `milestone_state` (state at `stage_end - 1`),
current `state`, `neg_states` (K = 4 states sampled **out-of-stage** in the
SAME episode), `adjacency` (∈ [0, 1], peaks at the milestone frame),
`is_critical`, `has_milestone`.

Active mask: `has_milestone` (drop frames the JSONL didn't cover). Loss is
averaged over the active M samples in the batch.

| term | what's compared | target | notes |
|---|---|---|---|
| `pos_loss` | `sim(milestone_image, milestone_state)` | **1.0** | image and its own ground-truth state should saturate |
| `adj_loss` | `sim(milestone_image, current_state)` | `adjacency` (critical) / `1.0` (ordinary) | image vs the CURRENT frame's state; the score rises monotonically across the critical phase, hitting 1.0 at the milestone |
| `neg_loss` | `sim(milestone_image, neg_state_k)` for k = 1..K | hinge: penalize anything `> neg_margin (= 0.3)` | uses **out-of-stage same-episode** negatives, *not* cross-episode |
| **total** | `pos_loss + adj_loss + neg_loss` | | all three weighted 1 : 1 : 1 (no separate λ's) |

---

## 3. Training loop (`train_similarity.py`)

```
for epoch in 0..max_epochs:                    # max_epochs: 10
    for batch in dataloader:                   # batch_size: 32, drop_last
        skip if no `has_milestone` in batch
        out = model.compute_loss(...)
        AdamW.step (lr 1e-4, wd 0.01, grad clip 1.0)
        log every 25 steps; save every 500 steps
        break if step >= max_steps (= 2000)
```

Saves `<exp_dir>/checkpoints/sim_step_N.pt` (`model + optimizer + step`) and
`sim_final.pt`. TensorBoard at `<exp_dir>/tb/`. Two prior runs already exist:

| exp | when | note |
|---|---|---|
| `data/exps/sim-AlohaCofMS-N3T9C4-0518.0223/` | 2026-05-18 02:23 | v1 |
| `data/exps/sim-AlohaCofMSv2-N3T9C4-0518.0618/` | 2026-05-18 06:18 | v2 — `adjacency` peaks at milestone instead of `future_frame_idx == milestone_frame`; `mask = has_milestone` (was `is_critical & has_milestone` in v1). Final ckpt `sim_final.pt` exists. |

---

## 4. How it ties into the rest of the project

- **Inputs come from the same `VivaDataset`** as MS5A / MS5B / MSv4 — the
  fields `milestone_image`, `adjacency`, etc. are computed there.
- **The `future_state_rule` knob we just added does NOT affect the sim
  trainer** as it currently stands, because `train_similarity.py` uses
  `batch['state']` (the **current** frame's state), not
  `batch['future_state']`. So choosing `milestone_fixed` /
  `sliding_then_hold` / `current` would only matter if the sim trainer were
  changed to read `future_state`. v1 of the sim module did consume
  `future_state`; v2 switched to `state` because it learns a smoother, more
  monotonic signal across the critical phase.
- **Inference use**: `sim_module.similarity(image_batch, state_batch)`
  returns a `[B]` cosine in [-1, 1]. Plugs in anywhere you want a
  "how close to milestone" score that doesn't need WAN.

---

## 5. Launch (when GPUs are free)

The canonical command:

```bash
CUDA_VISIBLE_DEVICES=<free_gpu> \
  /vePFS-East/comp_robot/shock/conda_envs/viva/bin/python \
  train_similarity.py --config config/train_similarity_aloha_coffee_v2.yaml
```

Single GPU, no `accelerate`. Wall clock for 2000 steps on the v2 run was
~1.5–2 h (varied due to dataloader contention). Memory: well under 10 GB.
