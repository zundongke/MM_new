# Value-GT Protocol (MM/ViVa)

**Source:** `viva_dataset.py::_compute_value(frame_idx, episode_length, episode_idx) → (v ∈ [0,1], is_critical: bool)`

## 1. Config block (`value_design`)

```yaml
dataset:
  milestones_jsonl: "…/milestones_*.jsonl"     # required for Modes 0/1/multi_crit
  value_design:
    num_stages: 5         # N — number of milestone stages
    ordinary_steps: 9     # T1 — synthetic-mode only (Mode 2)
    critical_steps: 3     # T2 — synthetic-mode only (Mode 2)
    v_stage: 1.0          # V — per-stage value increment (legacy modes)
    multi_critical: true  # switch into multi-critical anchor logic
    formulation: "staged_equal_split"   # "multi_critical_flat" | "staged_equal_split"
    future_state_rule: "milestone_fixed"  # affects future-state head, NOT value GT
```

## 2. Mode selection (priority order)

| order | mode | activation condition | shape |
|---|---|---|---|
| 0 | **`staged_equal_split` (SES)** | `formulation=="staged_equal_split"` AND ep has milestones | 5-plateau **staircase** 0 → 1 |
| 1 | **`multi_critical_flat`** | `multi_critical=True` AND ep has critical_windows AND not SES | piecewise-linear over M event-ends |
| 2 | **Real milestones (legacy)** | ep has `{start, critical_frame}` pairs, no multi-critical | per-stage ordinary→critical ramp |
| 3 | **Synthetic stages** | `value_design` set but no milestones loaded | T1+T2 split, fictitious boundaries |
| 4 | **Legacy linear** | no `value_design` at all | monotone 1.0 → 0.0 (original ViVa) |

## 3. Mode 0 — `staged_equal_split` (the active recipe for V1ms/V2md/V3fd)

For episode of length L with N stages partitioned at `pairs = [s_1, s_2, …, s_N]`:

- Each stage owns **1/N** of the [0, 1] range
- Within stage i with K_i critical windows `[(cs_j, ce_j)]`:
  - **stage_base** β_i = (i-1)/N
  - **anchors:**
    - φ_i(s_i) = 0
    - φ_i(o_i) = 1/(2N), where o_i = cs_1 of first critical window
    - φ_i(e_k^i) = 1/(2N) + k/(2N·K_i) for k = 1..K_i
    - plateau at 1/N after the last critical-window end
  - **v(t) = β_i + φ_i(t)**, always clamped to [0, 1]
- Edge case K_i = 0: linear ramp β_i → β_i + 1/N across the stage

Per-stage shape inside one stage:

```
β_i + 1/N ┐    ╭──────────────  (plateau)
          │   ╱
          │  ╱ (K events, equal jumps of 1/(2N·K) each)
          │ ╱
β_i + 1/(2N)─┤       (o_i: start of 1st critical window)
          │ /  (ordinary linear ramp)
β_i ──────┴──────────────────→ frame
         s_i           o_i              s_{i+1}
```

`is_critical = (frame ∈ any critical-window)`.

## 4. Mode 1 — `multi_critical_flat` (alternative)

Anchors are the M critical-event ends across the whole episode, ignoring stage structure:

- v(e_i − 1) = i/M for i = 1..M
- Linearly interpolated between consecutive ends

## 5. Future-state target rule (separate axis)

`value_design.future_state_rule` controls **future-state head**, not value GT. Per-frame target frame index for the model's future_state slot:

| rule | name | formula |
|---|---|---|
| `current` | sliding | f + critical_phase_length |
| `milestone_fixed` | **V1ms** | stage_end − 1 (fixed per stage) |
| `sliding_then_hold` | — | ordinary: slides; critical: stage_end − 1 |
| `milestone_during_critical` | **V2md** | ordinary: f + future_offset; critical: stage milestone |
| `fragment_end_during_critical` | **V3fd** | ordinary: f + future_offset; critical: end of current critical window |

The V1/V2/V3 names refer to this rule only — they all share the SES value-GT recipe.

## 6. Worked example — Task_A ep0

Milestone JSONL row for ep0 (truncated):

```
n_frames = 2075, N = 5,
pairs:  [(0,149,"approach"), (150,686,"flatten"), (750,1342,"fold"),
         (1500,1900,"press"), (1950,1960,"return")]
total critical_windows across episode: 24
```

SES GT values at key frames:

| frame | stage i | β_i | φ_i | v(t) |
|---|---|---|---|---|
| 0 | 1 (approach) | 0.0 | 0.0 | **0.00** |
| 100 | 1 | 0.0 | 1/10 · (100/149) | ~**0.067** (ord-ramp) |
| 200 | 2 (flatten) | 0.2 | small ord | **0.20+** |
| 500 | 2 | 0.2 | ~mid critical-events | ~**0.30** |
| 800 | 3 (fold) | 0.4 | early ord | ~**0.40** |
| 1500 | 4 (press) | 0.6 | 0 | **0.60** |
| 1900 | 4 | 0.6 | reaching plateau | ~**0.80** |
| 1960+ | 5 (return) | 0.8 | plateau | **1.00** |

This is the orange staircase used in every pred-vs-GT plot.

## 7. Returned tuple

```python
return v ∈ [0, 1], is_critical: bool
```

- `v` is the training target for the **value** latent (clamped to [0, 1])
- `is_critical` is used for logging / masking, not directly in the loss

Source line refs (MM/ViVa@`viva_dataset.py`): mode 0 lines 291–360, multi_critical_flat 362–387, mode 1 391–428, synthetic 430–453, legacy 285–289.
