# Wan Module: Supervision Signal Design (Full Episode)

## 1. Global Parameters

- Value per stage: \( V_{\text{stage}} \)
- Ordinary steps per stage: \( T_1 \)
- Critical steps per stage: \( T_2 \) (also the future-state prediction gap)
- Number of stages: \( N \)
- Total episode value:
\[
V_{\text{total}} = N \cdot V_{\text{stage}}
\]

## 2. Step Rewards

Each ordinary step receives reward \( R_1 \), each critical step receives reward \( R_2 \):

\[
R_1 = \frac{V_{\text{stage}}}{2T_1}, \qquad
R_2 = \frac{V_{\text{stage}}}{2T_2}
\]

Total episode reward:
\[
N \cdot (R_1 T_1 + R_2 T_2) = N \cdot V_{\text{stage}} = V_{\text{total}}
\]

## 3. Time Indexing

Let the global time step be \( T = 1, 2, \dots, N \cdot (T_1 + T_2) \).

For stage \( i \) (\( i = 1, \dots, N \)):

- Ordinary region: \( T = (i-1)(T_1+T_2) + 1 \) to \( (i-1)(T_1+T_2) + T_1 \)
- Critical region: \( T = (i-1)(T_1+T_2) + T_1 + 1 \) to \( i \cdot (T_1+T_2) \)

Let:
- \( t \in \{1, \dots, T_1\} \) = intra-stage ordinary step index
- \( k \in \{1, \dots, T_2\} \) = intra-stage critical step index (\( k = T - (i-1)(T_1+T_2) - T_1 \))

## 4. Global Supervision Signals

### 4.1 V-time (for ordinary steps)

For stage \( i \), ordinary step \( t \):

\[
V_{\text{time}}^{\text{global}}(i, t) = (i-1) \cdot V_{\text{stage}} + R_1 \cdot \frac{t}{T_2}
\]

### 4.2 V-sim (for critical steps)

For stage \( i \), critical step \( k \):

\[
V_{\text{sim}}^{\text{global}}(i, k) = (i-1) \cdot V_{\text{stage}} + \frac{V_{\text{stage}}}{2} + R_2 \cdot \frac{k}{T_1}
\]

### 4.3 Future-state prediction (for critical steps)

At each critical step, the model predicts the state \( T_2 \) steps ahead:

\[
\hat{s}_{T+T_2} = f_{\text{predict}}(s_T, a_T, \dots, a_{T+T_2-1})
\]

Loss function:

\[
\mathcal{L}_{\text{future}} = \| \hat{s}_{T+T_2} - s_{T+T_2}^{\text{true}} \|^2
\]

## 5. Summary Table

| Region | Global Supervision Signal |
|--------|---------------------------|
| Ordinary (stage \( i \), step \( t \)) | \( (i-1)V_{\text{stage}} + \frac{V_{\text{stage}}}{2T_1} \cdot \frac{t}{T_2} \) |
| Critical (stage \( i \), step \( k \)) | \( (i-1)V_{\text{stage}} + \frac{V_{\text{stage}}}{2} + \frac{V_{\text{stage}}}{2T_2} \cdot \frac{k}{T_1} \) |

## 6. Training Loss

\[
\mathcal{L} = \alpha \sum_{i=1}^{N} \sum_{t=1}^{T_1} \left\| \hat{V}_{\text{time}}(i,t) - V_{\text{time}}^{\text{global}}(i,t) \right\|^2
+ \beta \sum_{i=1}^{N} \sum_{k=1}^{T_2} \left\| \hat{V}_{\text{sim}}(i,k) - V_{\text{sim}}^{\text{global}}(i,k) \right\|^2
+ \gamma \mathcal{L}_{\text{future}}
\]

where \( \alpha, \beta, \gamma \) are hyperparameters.

## 7. Verification

At the final critical step of the last stage (\( i = N, k = T_2 \)):

\[
V_{\text{sim}}^{\text{global}}(N, T_2) = (N-1)V_{\text{stage}} + \frac{V_{\text{stage}}}{2} + \frac{V_{\text{stage}}}{2T_2} \cdot \frac{T_2}{T_1}
= (N-1)V_{\text{stage}} + \frac{V_{\text{stage}}}{2} + \frac{V_{\text{stage}}}{2T_1}
\]

This equals \( N \cdot V_{\text{stage}} \) only when \( T_1 = 1 \). The offset reflects the cross-supervision structure.