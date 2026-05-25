# Modifying Similarity Head Training: Ordinary vs. Critical Steps

## Problem Statement

Currently, the mask `is_critical & has_milestone` excludes all ordinary steps from training. As a result, the model outputs meaningless, uniformly high similarity (~0.95) for ordinary-step queries (e.g., frame 0) during inference.

## Proposed Solution

Train the similarity head with **different targets** for the two stage types:

| Stage Type | Desired Behavior | Training Target |
|------------|------------------|------------------|
| **Ordinary-step** | Output high similarity (confidence) | `1.0` |
| **Critical-step** | Output continuous proximity to milestone | `adjacency` (0 to 1) |

## Implementation Steps

### 1. Locate the contrastive loss function

In `viva_model.py`, find `_compute_contrastive_loss` or where the mask `is_critical & has_milestone` is applied.

### 2. Current code (likely)

```python
mask = is_critical & has_milestone
if mask.sum() == 0:
    return 0.0

sim = self.similarity_head(milestone_image[mask], future_state[mask])
target = adjacency[mask]  # continuous 0~1
loss = F.mse_loss(sim, target)