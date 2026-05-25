"""Render a multi-page PDF documenting the training supervision signals of
MM/ViVa: value GT (multi_critical formula) and future-state GT (3 rules).

Output: /vePFS-East/comp_robot/zundong/MM/ViVa/docs/supervision_signals.pdf
"""
import os, sys
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PDF = "/vePFS-East/comp_robot/zundong/MM/ViVa/docs/supervision_signals.pdf"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def new_page(title=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    if title:
        fig.text(0.07, 0.94, title, fontsize=17, weight="bold")
        fig.text(0.07, 0.92, "─" * 90, fontsize=8, color="#bbb", family="monospace")
    fig.text(0.07, 0.04,
             "MM/ViVa supervision signals  ·  aloha-coffee  ·  viva_dataset.py / viva_model.py",
             fontsize=7, color="#888")
    return fig


def text_block(fig, x, y, lines, fontsize=10, family="DejaVu Sans",
               color="#111", weight="normal", lh=0.022):
    for i, ln in enumerate(lines):
        fig.text(x, y - i * lh, ln, fontsize=fontsize, family=family,
                 color=color, weight=weight)


def page_title():
    fig = new_page()
    fig.text(0.5, 0.74, "MM/ViVa training supervision signals",
             ha="center", fontsize=26, weight="bold")
    fig.text(0.5, 0.68, "what the value head and the future-state head are minimized against",
             ha="center", fontsize=12)
    fig.text(0.5, 0.58,
             "Models covered:\n"
             "  V1ms  (milestone_fixed,             multi_critical=True)\n"
             "  V2md  (milestone_during_critical,    multi_critical=True)\n"
             "  V3fd  (fragment_end_during_critical, multi_critical=True)\n"
             "  MS5A  (milestone_fixed,             multi_critical=False — legacy)\n"
             "  baseline ViVa  (no value_design — legacy linear)",
             ha="center", fontsize=10, family="monospace")
    fig.text(0.5, 0.40,
             "Dataset: aloha-coffee (51 episodes × 1100 frames @ 50 fps)\n"
             "Backbone: Wan2.2-TI2V-5B (5.0 B params)\n"
             "Latent layout: 7 slots — blank | state | 3 cameras | future_state | value",
             ha="center", fontsize=10, color="#333")
    return fig


def page_loss():
    fig = new_page("1. The training loss — two heads, two GT signals")
    text_block(fig, 0.07, 0.86, [
        "viva_model.py:248-256, train_step():",
        "",
        "    loss = loss_weight_future_state * MSE(future_state_pred, future_state_GT)",
        "         + loss_weight_value        * MSE(value_pred,        value_GT)",
        "",
        "Per the configs (V1ms / V2md / V3fd):",
        "    loss_weight_future_state = 0.5",
        "    loss_weight_value        = 1.0",
    ], fontsize=10, family="monospace")
    text_block(fig, 0.07, 0.62, [
        "Two parallel supervision signals per frame:",
        "",
        "  •  VALUE GT          v_t ∈ [0, 1]  (in theory — actually can exceed 1, see page 4)",
        "                        scalar, one number per frame",
        "  •  FUTURE-STATE GT   s_t ∈ ℝ¹⁴      14-dim robot state at a future frame",
        "                        the target frame depends on `future_state_rule`",
    ], fontsize=11)
    text_block(fig, 0.07, 0.42, [
        "Identical for V1ms and V2md and V3fd:  num_stages=3, ordinary_steps=9,",
        "critical_steps=4, v_stage=1.0, multi_critical=True.  The three configs",
        "differ ONLY in `future_state_rule`.  So the value GT is bit-exact identical",
        "between V1ms / V2md / V3fd; the future-state GT differs.",
        "",
        "MS5A uses the same future_state_rule as V1ms (milestone_fixed) but with",
        "`multi_critical=False`, so its value GT comes from a different formula.",
    ], fontsize=10, family="monospace")
    return fig


def page_value_formula():
    fig = new_page("2. Value GT — the `multi_critical=True` formula")
    text_block(fig, 0.07, 0.86, [
        "Source: viva_dataset.py :: _compute_value(frame_idx, episode_length, episode_idx)",
        "",
        "Inputs:",
        "    frame_idx t        the frame to query",
        "    episode_length N   total frames in this episode",
        "    episode_idx ep     used to look up critical_windows[ep] from the JSONL",
    ], fontsize=10, family="monospace")
    text_block(fig, 0.07, 0.72, [
        "    cws = self._episode_critical_windows[ep]            # list of (start, end) pairs",
        "    M   = len(cws)                                       # number of critical events",
        "    event_ends = [ce - 1 for _, ce in cws]               # last-frame-in-each critical-window",
        "",
        "    completed = sum(1 for ee in event_ends if ee <= t)   # how many events are done at t",
        "",
        "    prev_anchor = event_ends[completed - 1] if completed > 0 else 0",
        "    next_anchor = event_ends[completed]     if completed < M else (N - 1)",
        "    span        = max(next_anchor - prev_anchor, 1)",
        "    progress    = clip((t - prev_anchor) / span, 0, 1)",
        "",
        "    v = (completed + progress) / M",
        "    return v, in_critical_flag",
    ], fontsize=10, family="monospace")
    text_block(fig, 0.07, 0.40, [
        "Plain-English summary:",
        "",
        "  v_t  =  (number of critical events finished + linear progress to the next) / M",
        "",
        "It's a piecewise-linear curve anchored at each event_end:",
        "    v(event_end_i) = i / M     for i = 1, 2, …, M",
        "",
        "Between event ends the curve interpolates linearly.  The CRITICAL_WINDOWS",
        "list comes from the milestones JSONL — each milestone can contribute multiple",
        "critical windows (e.g. capsule-insert has 2 windows in aloha-coffee).",
    ], fontsize=10)
    return fig


def page_value_trace():
    fig = new_page("3. Value GT — worked example (aloha-coffee episode 1)")
    text_block(fig, 0.07, 0.86, [
        "Episode 1 milestones JSONL:",
        "    n_frames = 1100, num_milestones = 3 (capsule, place cup, press buttons)",
        "    Flat critical_windows across milestones (M = 5):",
        "        [(624,636), (768,780), (936,948), (996,1008), (1068,1080)]",
        "    event_ends = [635, 779, 947, 1007, 1079]",
    ], fontsize=10, family="monospace")
    # Table-like trace
    ax = fig.add_axes([0.07, 0.36, 0.86, 0.40]); ax.axis("off")
    headers = ["t", "completed", "prev", "next", "span", "progress", "v_GT"]
    rows = [
        ["   0", "0", "   0", " 635", " 635", "0/635 = 0.000",  "0/5 = 0.000"],
        [" 200", "0", "   0", " 635", " 635", "200/635 = 0.315","0.315/5 = 0.063"],
        [" 635", "1", " 635", " 779", " 144", "0/144 = 0.000",  "1/5 = 0.200"],
        [" 700", "1", " 635", " 779", " 144", "65/144 = 0.451", "(1+0.451)/5 = 0.290"],
        [" 779", "2", " 779", " 947", " 168", "0/168 = 0.000",  "2/5 = 0.400"],
        [" 900", "2", " 779", " 947", " 168", "121/168 = 0.720","(2+0.720)/5 = 0.544"],
        [" 947", "3", " 947", "1007", "  60", "0/60 = 0.000",   "3/5 = 0.600"],
        ["1007", "4", "1007", "1079", "  72", "0/72 = 0.000",   "4/5 = 0.800"],
        ["1079", "5", "1079", "1099", "  20", "0/20 = 0.000",   "5/5 = 1.000"],
        ["1099", "5", "1079", "1099", "  20", "20/20 = 1.000",  "(5+1)/5 = 1.200  ← !"],
    ]
    cells = [headers] + rows
    tbl = ax.table(cellText=cells, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(8.5); tbl.scale(1, 1.4)
    # header style
    for j in range(len(headers)):
        tbl[0, j].set_facecolor("#3060c0"); tbl[0, j].set_text_props(color="white", weight="bold")
    # highlight the overshoot row
    for j in range(len(headers)):
        tbl[len(rows), j].set_facecolor("#ffe8e8")
    text_block(fig, 0.07, 0.30, [
        "Last row (red) shows the GT overshoot: at the final frame of episode 1 the",
        "formula evaluates to 1.2 — past the [0, 1] range the model's value head",
        "clamps to at inference.  See page 4 for the implication.",
    ], fontsize=10)
    return fig


def episode_value_curves():
    """Build the V1ms multi_critical and MS5A legacy curves for episode 1
       to put on a single figure."""
    from omegaconf import OmegaConf
    from viva_dataset import VivaDataset
    COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"
    cfg = OmegaConf.load("/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml")
    vd = cfg.dataset.value_design
    ds_mc = VivaDataset(data_paths=[COFFEE],
                        video_height=cfg.common.video_height,
                        video_width=cfg.common.video_width,
                        future_offset=int(cfg.dataset.future_offset),
                        value_design=dict(num_stages=int(vd.num_stages),
                                          ordinary_steps=int(vd.ordinary_steps),
                                          critical_steps=int(vd.critical_steps),
                                          v_stage=float(vd.v_stage),
                                          future_state_rule=str(vd.future_state_rule),
                                          multi_critical=bool(vd.get('multi_critical', False))),
                        milestones_jsonl=cfg.dataset.milestones_jsonl)
    n = int(ds_mc._subdataset_episode_lengths[0][1])
    cws = ds_mc._episode_critical_windows.get(1, [])
    v_mc = np.array([ds_mc._compute_value(t, n, 1)[0] for t in range(n)])
    # MS5A: load its cached gt_staged
    p = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/viva-AlohaCofMS5A-N3T9C4-0519.0326/compare_video_5A_vs_v4_ep1.npz"
    M = np.load(p, allow_pickle=True)
    v_legacy = M["gt_staged"].astype(float)
    return n, v_mc, v_legacy, cws


def page_value_curves_plot():
    fig = new_page("4. Value GT — picture for episode 1, plus the >1 issue")
    n, v_mc, v_legacy, cws = episode_value_curves()
    ax = fig.add_axes([0.10, 0.42, 0.83, 0.40])
    ax.plot(np.arange(n), v_mc, color="tab:blue", lw=2.0,
            label="V1ms / V2md / V3fd  (multi_critical, M=5)")
    ax.plot(np.arange(n), v_legacy, color="tab:orange", lw=1.6,
            label="MS5A  (legacy staged, N=3)")
    for s, e in cws:
        ax.axvspan(s, e, color="orange", alpha=0.18)
    ax.axhline(1.0, color="red", lw=0.6, ls=":", alpha=0.7)
    ax.text(1010, 1.05, "v = 1.0", color="red", fontsize=8)
    ax.set_xlabel("frame index t")
    ax.set_ylabel("value GT v(t)")
    ax.set_ylim(-0.05, 1.30); ax.set_xlim(0, n)
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Aloha-coffee episode 1 (1100 frames) — two training targets", fontsize=11)

    text_block(fig, 0.07, 0.33, [
        "Reads:",
        "  • V1ms / V2md / V3fd target: piecewise-linear, anchored at each critical-window end.",
        "    Rises 0 → 0.20 → 0.40 → 0.60 → 0.80 → 1.00 over the 5 critical events,",
        "    then OVERSHOOTS to 1.20 in the tail because the formula treats post-last-event",
        "    progress as if there were a 6th event.",
        "",
        "  • MS5A target: smooth ramp via the legacy 3-stage formula. Caps cleanly at 1.0",
        "    because it computes v / v_total where v ≤ v_total.",
        "",
        "Consequence: V1ms / V2md / V3fd's value head is trained on targets that exceed 1.0,",
        "but `predict_value` clamps outputs to [0, 1] at inference.  Training/inference",
        "mismatch in the tail → systematic high-value bias → saturation at frame 0 / OOD inputs.",
    ], fontsize=10)
    return fig


def page_future_state():
    fig = new_page("5. Future-state GT — the three rules")
    text_block(fig, 0.07, 0.86, [
        "viva_dataset.py :: __getitem__ branch on value_design.future_state_rule:",
        "",
        "  'milestone_fixed'                (V1ms, MS5A)",
        "       future_state_GT = state at  (stage_end - 1)",
        "       i.e. the state at the LAST frame of the stage this frame falls in.",
        "       Constant within a stage.",
        "",
        "  'milestone_during_critical'      (V2md)",
        "       if frame is in ordinary phase:",
        "           future_state_GT = state at  (t + future_offset)        # sliding",
        "       if frame is in critical phase:",
        "           future_state_GT = state at the milestone frame         # fixed anchor",
        "",
        "  'fragment_end_during_critical'   (V3fd)",
        "       if frame is in ordinary phase:",
        "           future_state_GT = state at  (t + future_offset)        # sliding",
        "       if frame is in critical phase:",
        "           future_state_GT = state at the end of the fragment     # fixed anchor",
        "",
        "All three use the same shared backbone and the same value GT.  Only the",
        "future-state target changes — which steers the latent representation differently",
        "and indirectly affects value predictions.",
    ], fontsize=10, family="monospace")
    text_block(fig, 0.07, 0.32, [
        "Loss-weight comparison (loss_weight_future_state=0.5 vs loss_weight_value=1.0):",
        "  • future-state contributes 0.5 × MSE_over_14_dims",
        "  • value contributes 1.0 × MSE_of_1_scalar",
        "",
        "In raw gradient magnitude, the future-state head sees ~7× more dimensions but",
        "half the weight, so it dominates the early gradient signal.  This is why",
        "step-500 V2md saturates at 1.0 on value: the future-state pathway is shaping",
        "the backbone first, value calibration catches up later.",
    ], fontsize=10)
    return fig


def page_implications():
    fig = new_page("6. Implications + the frame-0 saturation chain")
    text_block(fig, 0.07, 0.86, [
        "Why V1ms outputs 1.0 at frame 0 (where GT = 0):",
        "",
        "  1.  Value GT exceeds 1.0 in the episode tail (formula overshoot, page 3-4).",
        "      → value head learned 'predicted raw value can be high'.",
        "",
        "  2.  Frame-0 input (robot arms-up rest pose) is visually similar to the",
        "      episode-end pose (also arms-up, task-done). Model sees ONE frame at a time,",
        "      no temporal context, so it can't distinguish.",
        "",
        "  3.  V1ms only trained for 2,500 steps. Value calibration on rare inputs",
        "      (frame 0) hasn't converged.  MS5A trained for 8,000 steps and outputs 0.0",
        "      correctly at frame 0.",
        "",
        "  4.  Inference clamps to [0, 1], so anything ≥ 1.0 in the raw output gets",
        "      pinned to exactly 1.0 — the visible saturation.",
    ], fontsize=11)
    text_block(fig, 0.07, 0.50, [
        "Suggested fixes (in increasing cost):",
        "",
        "  A.  Cap the value GT formula at 1.0:",
        "        if completed >= M: return 1.0, in_crit",
        "      Removes the post-last-event overshoot.  No retraining cost beyond a partial",
        "      fine-tune; the bias would drop immediately.",
        "",
        "  B.  Sample frame 0 (and last few frames) more frequently in training.",
        "      Currently the future_offset=50 window means frames near the boundary are",
        "      under-sampled.  Add explicit boundary samples.",
        "",
        "  C.  Train past step 2500.  MS5A only became clean at step 8000.  Both 'ours'",
        "      configs hit their max_steps=2500 cap; resuming to 8000 may close most of",
        "      the gap on its own.",
    ], fontsize=10)
    text_block(fig, 0.07, 0.16, [
        "Artifacts referenced:",
        "  • viva_dataset.py:_compute_value — value GT formula",
        "  • viva_model.py:predict_value     — clamps output to [0, 1]",
        "  • config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml — V1ms recipe",
        "  • config/train_repro_coffee_ms5a.yaml             — MS5A recipe",
    ], fontsize=9, family="monospace")
    return fig


def main():
    os.makedirs(os.path.dirname(PDF), exist_ok=True)
    with PdfPages(PDF) as pdf:
        for p in [page_title(), page_loss(), page_value_formula(),
                  page_value_trace(), page_value_curves_plot(),
                  page_future_state(), page_implications()]:
            pdf.savefig(p); plt.close(p)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    main()
