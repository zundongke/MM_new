# Dual-Slope Normalized Value Assignment

## Definitions

Let:
- $T$ = total number of frames in an episode
- $M$ = total number of **critical steps** in the episode
- $r$ = slope ratio: $r = \Delta_{\text{crit}} / \Delta_{\text{ord}}$ (e.g., $r = 3$)

Where:
- $\Delta_{\text{crit}}$ = value increment per critical step
- $\Delta_{\text{ord}}$ = value increment per ordinary step

---

## Normalization Condition

The total value sums to 1:

$$ M \cdot \Delta_{\text{crit}} + (T - M) \cdot \Delta_{\text{ord}} = 1 $$

Substituting $\Delta_{\text{crit}} = r \cdot \Delta_{\text{ord}}$:

$$ M \cdot (r \cdot \Delta_{\text{ord}}) + (T - M) \cdot \Delta_{\text{ord}} = 1 $$

$$ \Delta_{\text{ord}} \cdot (rM + T - M) = 1 $$

$$ \Delta_{\text{ord}} \cdot ((r - 1)M + T) = 1 $$

Thus:

$$ \boxed{\Delta_{\text{ord}} = \frac{1}{(r - 1)M + T}} $$

$$ \boxed{\Delta_{\text{crit}} = \frac{r}{(r - 1)M + T}} $$

---

## Update Rule

Initialize:

$$ v[0] = 0 $$

For each frame $t$ from $1$ to $T-1$:

$$ v[t] = v[t-1] + 
\begin{cases}
\Delta_{\text{crit}}, & \text{if step } t \text{ is critical} \\[4pt]
\Delta_{\text{ord}}, & \text{otherwise}
\end{cases} $$

---

## Guarantee

$$ v[T-1] = 1.0 \quad \text{(exact, up to floating-point precision)} $$

---

## Example (ep0)

Given:
- $T = 2074$
- $M = 24$ (critical steps count)
- $r = 3$

Then:

$$ (r - 1)M + T = (2) \cdot 24 + 2074 = 48 + 2074 = 2122 $$

$$ \Delta_{\text{ord}} = \frac{1}{2122} \approx 0.000471 $$

$$ \Delta_{\text{crit}} = \frac{3}{2122} \approx 0.001414 $$

Verification:

$$ 
\begin{aligned}
\text{Total} &= 24 \times 0.001414 + 2050 \times 0.000471 \\
&= 0.03394 + 0.96555 = 0.9995 \approx 1.0
\end{aligned}
$$

---

## Key Properties

| Property | Original SES | Dual-Slope Model |
|----------|--------------|------------------|
| Plateaus | Yes (long constant segments) | **No** |
| Critical step contribution | Implicit, stage-dependent | **Explicit, constant ($r \times \Delta_{\text{ord}}$)** |
| Ordinary step contribution | Zero during plateaus | **Constant ($\Delta_{\text{ord}}$)** |
| Prior collapse risk | High | **Low** |
| Curve shape | Staircase + ramps | Near-linear with slope changes at critical steps |

---

## Comparison: Original vs. Dual-Slope

### Original SES Value Pattern

$$ v(t) = \frac{i}{N} \quad \text{for } t \in [\text{cw\_ends}[K-1],\; s_{i+1}] $$

- Long plateaus (constant value)
- Discontinuous derivative
- Model can cheat by predicting stage-wise constants

### Dual-Slope Value Pattern

$$ \frac{dv}{dt} = 
\begin{cases}
\frac{r}{(r-1)M + T}, & \text{at critical steps} \\[6pt]
\frac{1}{(r-1)M + T}, & \text{at ordinary steps}
\end{cases} $$

- Strictly increasing
- No plateaus
- Model must distinguish critical vs. ordinary steps

---

## Optional Extension: Stage-aware with No Plateaus

If you want to retain stage information without plateaus, treat stages as **event density indicators**:

- Each stage $i$ has its own $M_i$ critical steps
- Value update remains **continuous across stage boundaries**
- No reset, no jump, no constant segments

The cumulative value at the end of stage $i$ is:

$$ v_{\text{end of stage } i} = \frac{\sum_{j=1}^{i} \left( r \cdot M_j + (L_j - M_j) \right)}{(r-1)M_{\text{total}} + T} $$

where $L_j$ is the length (in frames) of stage $j$.

---

## Summary

| Aspect | Formula |
|--------|---------|
| Ordinary step increment | $\displaystyle \Delta_{\text{ord}} = \frac{1}{(r-1)M + T}$ |
| Critical step increment | $\displaystyle \Delta_{\text{crit}} = \frac{r}{(r-1)M + T}$ |
| Value at time $t$ | $\displaystyle v[t] = \sum_{k=1}^{t} \left( \mathbf{1}_{\text{crit}(k)} \cdot \Delta_{\text{crit}} + \mathbf{1}_{\text{ord}(k)} \cdot \Delta_{\text{ord}} \right)$ |
| Final value | $v[T-1] = 1$ |