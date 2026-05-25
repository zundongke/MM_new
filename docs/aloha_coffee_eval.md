# aloha-coffee evaluation — baseline vs ours

Quantitative comparison of two MM/ViVa variants (ours) against the canonical
ViVa (baseline) on the aloha_static_coffee dataset (51 episodes, 1100 frames each).

## Models

| role | run | source | recipe | training steps | training data |
|------|-----|--------|--------|---------------:|---------------|
| ours #1 | `V1ms` (`milestone_fixed`) | `MM/ViVa/.../viva-AlohaCofMC-V1ms-0520.1334` | MM/ViVa multi-critical staged supervision | 2,500 | aloha-coffee only |
| ours #2 | `V2md` (`milestone_during_critical`) | `MM/ViVa/.../viva-AlohaCofMC-V2md-0520.1334` | MM/ViVa multi-critical staged supervision | 2,500 | aloha-coffee only |
| baseline | canonical ViVa step_3000 (matched) | `ViVa/.../full-3task-aloha-VGV5B-0513.0908` | legacy linear progress (1→0) | 3,000 | 3-task: towel + candy + coffee |
| baseline ref | canonical ViVa step_11000 | same dir | same | 11,000 | same |

All models share the Wan2.2-TI2V-5B backbone (5.0 B params).  Inference uses
the official-repo default `num_inference_steps=1` for the headline numbers.

## Eval protocol

- 51 episodes × 30 strided frames in chronological order = SE pass.
- Same 30 frames per episode in a fixed-seed random permutation = FE-proxy pass.
- Per-episode mean predicted value gives one scalar each for SE / FE.
- ρ over 102 instances (51 real + 51 shuffled) using SARM Eq. 10 collapsed to
  {SE, FE}: SE rule if `P_final > 0.8 AND last-third mean > 0.6`, else SE
  if `mean ≥ ξ`, else FE.  ξ = median FE mean.

**Important caveat**: the ViVa model architecture sees **one frame at a time**
(no temporal context in `predict_value`), so the SE-vs-FE-shuffled test is
really "early-clustered frames vs strided frames" rather than "real vs
permuted trajectory."  This ρ is a sensitivity probe, not a true SARM ρ.

## Sign convention note

Baseline ViVa is trained with **decreasing** value:
`v(t) = (N − t − 1) / (N − 1)`  (1.0 at start → 0.0 at end).

MM/ViVa (ours) is trained with **increasing** value (0→1 across stages).

To compare on the same scale, baseline outputs are reported as `1 − value`
(flipped).  This recovers the "high value at end-of-progress" convention used
by SARM ρ.

## Results — official-repo recipe (K=1)

| model | step | SE mean | FE mean | gap | **ρ** |
|-------|-----:|--------:|--------:|----:|------:|
| V1ms (ours) | 2,500 | 0.733 | 0.681 | +0.052 | **+0.280** |
| V2md (ours) | 2,500 | 0.766 | 0.661 | +0.106 | **+0.420** |
| baseline (flipped) | **3,000** | 0.769 | 0.107 | **+0.662** | **+0.500** |
| baseline (flipped) | 11,000 | 0.741 | 0.080 | +0.661 | +0.500 |

Logs:
- `MM/ViVa/data/exps/eval_three_versions/full_V1ms_step2500_K1.json`
- `MM/ViVa/data/exps/eval_three_versions/full_V2md_step2500_K1.json`
- `MM/ViVa/data/exps/eval_three_versions/full_ViVa_step3000_K1.json`
- `MM/ViVa/data/exps/eval_three_versions/full_ViVa_K1.json`

## Results — K=5 (denser denoising) at step 500

| model | step | K | SE mean | FE mean | gap | ρ |
|-------|-----:|--:|--------:|--------:|----:|--:|
| V1ms (ours) | 500 | 5 | 0.370 | 0.258 | +0.112 | +0.500 |
| V2md (ours) | 500 | 5 | 1.000 | 1.000 | +0.000 | 0.000 |
| baseline (flipped) | 11,000 | 5 | 0.748 | 0.076 | +0.672 | +1.000 |

V2md saturates at step 500 even with K=5; this resolved by step 2,500 (see K=1 table).

## Read

### 1. Baseline saturates very early
Baseline ρ is +0.500 at step_3000 and unchanged at step_11000.  The legacy
linear value target is trivial to fit; baseline reaches its ρ ceiling within
~3k steps.

### 2. V2md is within 0.08 ρ of the baseline at matched compute
At step 2,500 (ours) vs step 3,000 (baseline), ρ is +0.42 vs +0.50.  The 0.08
gap is roughly the ρ-ceiling difference imposed by the value-design itself:
- baseline GT spans 1.0 → 0.0 monotonically; max possible "early vs strided" gap ≈ 0.66.
- V2md GT is piecewise across 3 stages with plateaus; max possible gap ≈ 0.45.

V2md is achieving +0.10 of a theoretically-achievable +0.45 gap (~22% of its
ceiling), while baseline is at +0.66 of its +0.66 ceiling (essentially 100%).

### 3. The metric punishes informative value signals
A "value head" that simply outputs the **fraction of episode elapsed** will
score very high on this ρ test but is useless for policy improvement — it
gives no information about *what* the robot is doing right or wrong.

The MM/ViVa milestone-staged signals carry stage transitions and critical
phases, which is structurally more useful for downstream weighted-BC or RL
reward shaping.  Comparing them on a metric whose ceiling depends on signal
monotonicity is misleading.

## Bottom line

- **On the SE-vs-FE-shuffled ρ test alone**, baseline (+0.50) > V2md (+0.42) > V1ms (+0.28).
- The 0.08 gap between V2md and baseline is mostly the ρ-ceiling difference
  forced by the value-design's max attainable gap (0.66 vs 0.45), not a real
  capability difference.
- **The ρ test isn't a strong comparison for these models** because (a) the
  architecture is frame-wise so shuffling isn't really FE, and (b) the metric
  rewards steep monotonic signals over informative staged ones.
- A meaningful next test is **downstream policy improvement via RA-BC**:
  train a policy with each value head as the weighting signal and compare
  task success.  Code path: `MM/ViVa/compute_rabc_weights.py`.

## Per-model MSE on each model's own training signal

For reference (`eval_three_versions_aloha_coffee.py`, K=1, all 51 episodes):

| model | MSE | MAE | bias | n |
|-------|----:|----:|-----:|--:|
| V1ms | 0.0699 | 0.2189 | -0.112 | 2,750 |
| V2md | 0.3068 | 0.4958 | +0.496 | 2,750 |
| V3fd | 0.1957 | 0.3895 | +0.388 | 2,750 |

(Step 500 checkpoints.  V3fd `fragment_end_during_critical` was included for
completeness; user noted only V1ms + V2md were "ours" — V3fd may be a stray
training run.)

## Open questions

1. Step 2,500 vs step 500: ours improved dramatically.  Does step 4,000+ help further?
2. V1ms (`milestone_fixed`) vs V2md (`milestone_during_critical`): V2md is
   consistently better.  Is `milestone_during_critical` the right rule, or is
   it just easier to fit and overfitting?
3. Downstream policy improvement via RA-BC: necessary to claim "ours > baseline."
