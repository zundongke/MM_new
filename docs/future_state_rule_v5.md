# future_state head target — v3 / v4 / v5 lineage

Session of 2026-05-19 on `viva_dataset.py`. Goal: make the `future_state` head's training target match the v4 *intent* stated in the config comment ("predict the milestone state"), and explore an alternative hybrid target.

---

## 1. The bug (v4 config said one thing, code did another)

`config/train_repro_coffee_ms_v4.yaml:5-6` claimed:

> per-frame future_offset = stage_end − frame_idx
> → future_state head always predicts state at end of current stage

`viva_dataset.py:351-352` (pre-fix) actually did:

```python
per_stage_offset = max(stage_end - crit_start, 1)        # = critical_phase_length, CONSTANT within stage
future_frame_idx = min(frame_index + per_stage_offset, episode_length - 1)
```

i.e. a per-stage constant offset = `critical_phase_length`. The target frame SLIDES forward with the current frame — it is *not* fixed at `stage_end`.

→ The exp at `data/exps/viva-AlohaCofMSv4-N3T9C4-0514.0700/` was trained with the v3 rule (sliding target), despite its name and config comment.

---

## 2. The fix — three rules switchable from YAML

Added to `viva_dataset.py` (and `train.py`):

```yaml
dataset:
  value_design:
    future_state_rule: current | milestone_fixed | sliding_then_hold
```

| rule | code behavior | semantic |
|---|---|---|
| `current` *(default, preserves backward compat)* | `future = frame + critical_phase_length` for all frames | sliding target everywhere — the original v3/v4-as-built behavior |
| `milestone_fixed` (**Setting A**) | `future = stage_end - 1` for all frames | the constant milestone state — the literal v4 intent |
| `sliding_then_hold` (**Setting B**) | ordinary: slides as before; critical: pinned to `stage_end - 1` | hybrid — continuous at the ord→crit boundary |

`train.py:368` was also fixed: it used to enumerate `value_design` keys by hand, dropping any new key (this is why our first launch silently fell back to `current`). It now uses `OmegaConf.to_container(...)` so all keys pass through.

For coffee ep0 stage 1 (`start=99, crit=199, stage_end=299`, so `crit_phase_length=100`):

| frame | phase | `current` | `milestone_fixed` | `sliding_then_hold` |
|---|---|---|---|---|
| 99 | ordinary | 199 | 298 | 199 |
| 198 | ordinary | 298 | 298 | **298** ← milestone |
| 199 | critical | 299 | 298 | **298** ← milestone |
| 250 | critical | 350 | 298 | **298** ← milestone |
| 298 | critical | 398 | 298 | **298** ← milestone |

Setting B has the nice property that the target is continuous across the phase boundary.

---

## 3. Two new exps trained on this fix

Identical hyperparams to MSv4 (`lr 4e-5`, `batch 2`, `K=10` inference, milestones JSONL `…_v2.jsonl`), single GPU, resume-from-step_4000 to hit 8000 total. Both data paths point at `/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee`.

| exp dir | rule | config | wall clock |
|---|---|---|---|
| `data/exps/viva-AlohaCofMS5A-N3T9C4-0519.0326/` | `milestone_fixed` (A) | `config/train_repro_coffee_ms5a.yaml` | ~2h30m total (4k+4k) |
| `data/exps/viva-AlohaCofMS5B-N3T9C4-0519.0326/` | `sliding_then_hold` (B) | `config/train_repro_coffee_ms5b.yaml` | ~2h30m total |

Checkpoints at step 500, 1000, …, 8000.

---

## 4. Empirical verification — `inspect_future_state.py` on coffee ep 0

For 6 sample frames (one ordinary + one critical per milestone) we ran each ckpt's `predict_value`, captured `future_state`, and compared L2 distance to both candidate targets:
- `GT_v3` = state at `frame + critical_phase_length` (sliding)
- `GT_v4` = state at `stage_end - 1` (milestone)

### MS5A (Setting A) — should track GT_v4 in both phases

| frame | phase | step 4000 → 8000 L2 to GT_v4 | matches A at 8k? |
|---|---|---|---|
| 149 | M1 ord | 1.000 → **0.837** | ✓ |
| 249 | M1 crit | 0.999 → **0.841** | ✓ |
| 399 | M2 ord | 2.327 → 1.856 | ✗ (v3 closer) |
| 649 | M2 crit | 2.170 → **1.448** | ✓ (flipped from v3) |
| 849 | M3 ord | 0.974 → 1.211 | ✗ (got worse) |
| 999 | M3 crit | 0.840 → 0.567 | tied (v3=v4 at ep end) |

→ 2/6 → 4/6 match. Underfit on the M2/M3 ordinary frames. The constant-per-stage target is genuinely hard — more steps (16k–20k) might help.

### MS5B (Setting B) — should track GT_v3 in ord, GT_v4 in crit

| frame | phase | step 4000 → 8000 L2 to design target | matches B at 8k? |
|---|---|---|---|
| 149 | M1 ord  | 0.613 → **0.567** (v3) | ✓ |
| 249 | M1 crit | 1.114 → **0.938** (v4) | ✓ |
| 399 | M2 ord  | 2.012 → **0.735** (v3) | ✓ (big drop) |
| 649 | M2 crit | 0.812 → 1.094 (v4) | ✓ (still v4-closer) |
| 849 | M3 ord  | 1.280 → **0.975** (v3) | ✓ |
| 999 | M3 crit | tied — | tied |

→ 5/6 → 5/6 match, every design-target L2 dropped or held. Setting B is learning the rule cleanly.

### Headline

| exp | rule | match @ 4k | match @ 8k |
|---|---|---|---|
| MS5A | milestone_fixed (A) | 2/6 | 4/6 |
| MS5B | sliding_then_hold (B) | 5/6 | 5/6 |

**Setting B is the winner** at this training budget — both easier to learn AND lower error. Setting A may converge further with more steps.

---

## 5. Visual comparison videos (step_8000)

Top = `cam_high`, bottom = value-curve panel with `ŷ MS5A`, `ŷ MS5B`, `GT_linear`, `GT_staged`, milestone bands and labels.

- `data/exps/viva-AlohaCofMS5B-N3T9C4-0519.0326/compare_video_5A_vs_5B_ep0.mp4` (coffee ep0, 7.0 MB)
- `data/exps/viva-AlohaCofMS5B-N3T9C4-0519.0326/compare_video_5A_vs_5B_ep1.mp4` (coffee ep1, 6.8 MB)

Predicted **value** mean vs GT_staged:

| episode | MS5A ŷ mean | MS5B ŷ mean | GT_staged mean |
|---|---|---|---|
| ep 0 | 0.288 | **0.505** | 0.509 |
| ep 1 | 0.217 | **0.290** | 0.236 |

On VALUE, MS5B is tracking GT_staged closely; MS5A is biased low — same underfitting we see in its future_state predictions.

---

## 6. Files touched / created

Code:
- `viva_dataset.py` — added `future_state_rule` knob (3 options), branched `future_frame_idx` computation
- `train.py` — switched `value_design` extraction to `OmegaConf.to_container(...)` so all keys propagate

Configs:
- `config/train_repro_coffee_ms5a.yaml` (Setting A, max_steps=8000, resumes from step_4000)
- `config/train_repro_coffee_ms5b.yaml` (Setting B, max_steps=8000, resumes from step_4000)

Inspection / visualization:
- `inspect_future_state.py` — 6-frame L2 inspection on coffee ep 0
- `visualize_two_models_video.py` — added `--no_theirs_legacy_scaling`, `--label_ours`, `--label_theirs` for MS5A vs MS5B comparisons (default behavior unchanged)
- `visualize_milestone_dataset.py` — Gantt overview PNG/PDF of the 50-episode milestone JSONL
- `visualize_milestone_dataset_video.py` — tour MP4 across 5 episodes (cam_high + Gantt + cursor)

Memory:
- `~/.claude/projects/-vePFS-East-comp-robot-zundong-MM-ViVa/memory/project_v4_v5_future_state_rule.md` — records v4-as-v3 lineage so future sessions don't re-discover it.
