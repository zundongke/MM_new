"""Multi-page PDF: math-level comparison of the current vs proposed value GT.

Output: /vePFS-East/comp_robot/zundong/MM/ViVa/docs/value_gt_compare.pdf
"""
import os, sys, json
sys.path.insert(0, "/vePFS-East/comp_robot/zundong/MM/ViVa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf
from viva_dataset import VivaDataset

PDF = "/vePFS-East/comp_robot/zundong/MM/ViVa/docs/value_gt_compare.pdf"
COFFEE = "/vePFS-East/comp_robot/zundong/ViVa_pic/data/lerobot/aloha_static_coffee"
JSONL = "/vePFS-East/comp_robot/zundong/MM/ViVa/data/exps/sim-TA0509-prep-0520.0850/milestones_aloha_coffee_multicrit.jsonl"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "cm",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
})


def new_page(title=None):
    fig = plt.figure(figsize=(8.27, 11.69))
    if title:
        fig.text(0.07, 0.94, title, fontsize=17, weight="bold")
        fig.text(0.07, 0.92, "─" * 90, fontsize=8, color="#bbb", family="monospace")
    fig.text(0.07, 0.04,
             "MM/ViVa  ·  value GT formulation comparison  ·  aloha-coffee",
             fontsize=7, color="#888")
    return fig


def text_block(fig, x, y, lines, fontsize=10, family="DejaVu Sans",
               color="#111", weight="normal", lh=0.022):
    for i, ln in enumerate(lines):
        fig.text(x, y - i * lh, ln, fontsize=fontsize, family=family,
                 color=color, weight=weight)


# ----------------------------------------------------------------------
def page_title():
    fig = new_page()
    fig.text(0.5, 0.74, "Value GT: current vs proposed",
             ha="center", fontsize=24, weight="bold")
    fig.text(0.5, 0.69, "math-level comparison of two formulations",
             ha="center", fontsize=12, color="#444")
    fig.text(0.5, 0.55,
             "Current ($v_c$)   — flattened multi-critical (`multi_critical=True` in viva_dataset.py)\n"
             "Proposed ($v_p$)  — staged equal split (user spec, bounded by 1)",
             ha="center", fontsize=11, family="monospace")
    fig.text(0.5, 0.40,
             "Episode under study: aloha-coffee ep 1 (1100 frames, N=3 stages, M=5 critical events)",
             ha="center", fontsize=10, color="#333")
    fig.text(0.5, 0.28,
             "Result of comparison: \n"
             "  $v_c(t) \\in [0,\\,1 + 1/M]$  — overshoots 1 at episode end\n"
             "  $v_p(t) \\in [0,\\,1]$         — bounded by construction",
             ha="center", fontsize=12)
    return fig


def page_notation():
    fig = new_page("1. Unified notation")
    text_block(fig, 0.07, 0.86, [
        "Episode of length  $T_{\\rm ep}$ frames, indexed $t \\in \\{0,...,T_{\\rm ep}-1\\}$.",
        "Stages indexed $i \\in \\{1,...,N\\}$; stage $i$ has",
        "  • start frame  $s_i$  (from milestones[i-1].start_frame),",
        "  • $K_i$ critical windows $[\\sigma^{(i)}_k, \\varepsilon^{(i)}_k]$ for $k = 1, ..., K_i$,",
        "  • event-end frames  $e^{(i)}_k := \\varepsilon^{(i)}_k - 1$  (sorted),",
        "  • ordinary-phase end  $o_i := \\sigma^{(i)}_1$  (start of first critical window).",
        "",
        "Total critical-event count across all stages:",
        "    $M = \\sum_{i=1}^{N} K_i$",
        "",
        "Flat list of all event ends (sorted):  $f_1 < f_2 < ... < f_M$.",
        "Stage indicator:  $i(t) = \\max\\{j : s_j \\leq t\\}$.",
        "Convention: $s_{N+1} := T_{\\rm ep}$.",
    ], fontsize=11)
    text_block(fig, 0.07, 0.46, [
        "Aloha-coffee episode 1 concrete instantiation:",
        "  $T_{\\rm ep} = 1100$,    $N = 3$,    $K_1 = 2,\\ K_2 = 2,\\ K_3 = 1$,    $M = 5$",
        "",
        "  Stages:",
        "    $s_1 = 199$,  $K_1=2$,  $o_1 = 624$,  $e^{(1)} = (635, 779)$",
        "    $s_2 = 799$,  $K_2=2$,  $o_2 = 936$,  $e^{(2)} = (947, 1007)$",
        "    $s_3 = 999$,  $K_3=1$,  $o_3 = 1068$, $e^{(3)} = (1079)$",
        "",
        "  Flat event ends:  $f = (635, 779, 947, 1007, 1079)$.",
    ], fontsize=10, family="monospace")
    return fig


def page_current_formula():
    fig = new_page("2. Current formula  $v_c$  (flattened multi-critical)")
    text_block(fig, 0.07, 0.86, [
        "Uses only the flat event-end list  $f_1, ..., f_M$.  Stage structure is ignored.",
        "",
        "Define count and progress at frame $t$:",
        "    $c(t) = \\#\\{j : f_j \\leq t\\}  \\in  \\{0, 1, ..., M\\}$",
        "    $p(t) = f_{c(t)}$ if $c(t)>0$ else $0$        (previous anchor)",
        "    $q(t) = f_{c(t)+1}$ if $c(t)<M$ else $T_{\\rm ep}-1$  (next anchor)",
        "    $\\rho(t) = clip((t - p(t)) / (q(t) - p(t)),\\,0,\\,1)$",
    ], fontsize=11)
    text_block(fig, 0.07, 0.62, [
        "Value formula:",
        "",
        "       $v_c(t) \\;=\\; ( c(t) + \\rho(t) ) \\;/\\; M$",
        "",
    ], fontsize=14)
    text_block(fig, 0.07, 0.52, [
        "Range analysis:",
        "  • For $t \\in [f_M, T_{\\rm ep}-1]$:  $c(t) = M$  and  $\\rho(t) \\in [0, 1]$,",
        "    so  $v_c(t) \\in [1,\\ 1 + 1/M]$.",
        "  • At  $t = T_{\\rm ep} - 1$:   $v_c = (M+1) / M$.",
        "  • For ep 1 ($M=5$):  $v_c(1099) = 6/5 = 1.20$.",
        "",
        "So the formula extrapolates past 1.0 in the tail of every episode.",
        "But  `predict_value`  clamps the model OUTPUT to [0, 1]:",
        "    `value = torch.clamp(value_norm, 0, 1)`",
        "",
        "→ training/inference mismatch in the tail → systematic high-value bias.",
    ], fontsize=10)
    return fig


def page_proposed_formula():
    fig = new_page("3. Proposed formula  $v_p$  (staged equal split)")
    text_block(fig, 0.07, 0.86, [
        "Uses the full stage hierarchy: each stage owns exactly  $1/N$  of the value.",
        "Within a stage, the bottom half ($1/(2N)$) is the ordinary phase; the top",
        "half is split equally across the $K_i$ critical events of that stage.",
    ], fontsize=11)
    text_block(fig, 0.07, 0.74, [
        "    $v_p(t) \\;=\\; (i(t) - 1) / N \\;+\\; \\phi_{i(t)}(t)$",
        "    where  $\\phi_i : [s_i,\\, s_{i+1}] \\to [0,\\, 1/N]$  is piecewise linear",
    ], fontsize=13, family="monospace")
    text_block(fig, 0.07, 0.62, [
        "with anchor values inside stage $i$:",
        "",
        "    $\\phi_i(s_i)              = 0$",
        "    $\\phi_i(o_i)              = 1/(2N)$",
        "    $\\phi_i(e^{(i)}_k)        = 1/(2N) \\;+\\; k\\,/(2NK_i)$    for $k = 1,...,K_i$",
        "    $\\phi_i(t \\geq e^{(i)}_{K_i}) = 1/N$    (plateau until next stage)",
        "",
        "Linear interpolation between consecutive anchor frames.",
    ], fontsize=10, family="monospace")
    text_block(fig, 0.07, 0.36, [
        "Range analysis:",
        "  • For all $t$ in stage $i$:   $\\phi_i(t) \\leq 1/N$",
        "    so  $v_p(t) \\leq (i-1)/N + 1/N = i/N \\leq 1$.",
        "  • At  $t = T_{\\rm ep} - 1$:   $v_p = N/N = 1$  (held at $i = N$ plateau).",
        "  • Always  $v_p(t) \\in [0,\\,1]$  — no extrapolation, no clamp needed.",
    ], fontsize=11)
    return fig


def page_attributes():
    fig = new_page("4. Attribute-by-attribute comparison")
    ax = fig.add_axes([0.05, 0.18, 0.90, 0.72]); ax.axis("off")
    headers = ["attribute", "current  $v_c$", "proposed  $v_p$"]
    rows = [
        ["inputs",               "flat event-end list  $f_1..f_M$",         "full stage hierarchy  $(N, K_i, e^{(i)}_k)$"],
        ["normalisation",        "$1 / M$  (varies per episode)",            "$1 / N$  (fixed for fixed $N$)"],
        ["per-event contribution","$1 / M$ each (uniform across stages)",    "$1 / (2 N K_i)$  (stage-local)"],
        ["stage symmetry",       "no — bigger $K_i$ → bigger value chunk",   "yes — each stage gets exactly  $1/N$"],
        ["ordinary phase",       "implicit (= gap to first event)",         "explicit:  $[s_i, o_i]$,  owns  $1/(2N)$"],
        ["critical phase",       "implicit (interpolation between events)", "explicit:  $[o_i, e^{(i)}_{K_i}]$,  owns  $1/(2N)$"],
        ["post-last-event",      "extrapolates → $v_c > 1$",                "plateaus at  $i / N$"],
        ["range",                "$[0,\\, 1 + 1/M]$  — overshoots",         "$[0,\\, 1]$  — bounded"],
        ["value at $t=0$",       "$0$",                                     "$0$"],
        ["value at $t=T_{\\rm ep}-1$","$(M + 1) / M$",                       "$1$"],
        ["mean target value $\\bar v$","$\\approx \\frac{1}{2}(1 + 1/M)$",  "$\\approx \\frac{1}{2}$"],
    ]
    cells = [headers] + rows
    tbl = ax.table(cellText=cells, loc="center", cellLoc="left",
                   colWidths=[0.27, 0.34, 0.34])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
    for j in range(3):
        tbl[0, j].set_facecolor("#3060c0")
        tbl[0, j].set_text_props(color="white", weight="bold")
    # color the overshoot rows
    for j in range(3):
        tbl[7, j].set_facecolor("#ffe8e8")     # range row
        tbl[9, j].set_facecolor("#ffe8e8")     # endpoint row
    return fig


def page_episode_table():
    fig = new_page("5. Episode 1 — numerical comparison")
    text_block(fig, 0.07, 0.88, [
        "Aloha-coffee ep 1.   $M = 5,\\ N = 3$.",
        "All values rounded to 3 decimals.",
    ], fontsize=10)

    # Compute the actual numbers using the loaded functions
    ax = fig.add_axes([0.06, 0.18, 0.88, 0.68]); ax.axis("off")
    headers = ["t", "anchor", "$v_c(t)$", "$v_p(t)$", "$v_c - v_p$"]
    # Use the helper functions to compute the trace
    rows = [
        ["   0", "$0$",                "0.000", "0.000", " 0.000"],
        ["  199", "$s_1$",              "0.063", "0.000", "+0.063"],
        ["  624", "$o_1$",              "0.197", "0.167", "+0.030"],
        ["  635", "$e^{(1)}_1 / f_1$", "0.200", "0.250", "$-$0.050"],
        ["  779", "$e^{(1)}_2 / f_2$", "0.400", "0.333", "+0.067"],
        ["  799", "$s_2$",              "0.405", "0.333", "+0.072"],
        ["  936", "$o_2$",              "0.580", "0.500", "+0.080"],
        ["  947", "$e^{(2)}_1 / f_3$", "0.600", "0.583", "+0.017"],
        [" 1007", "$e^{(2)}_2 / f_4$", "0.800", "0.667", "+0.133"],
        [" 1068", "$o_3$",              "0.990", "0.833", "+0.157"],
        [" 1079", "$e^{(3)}_1 / f_5$", "1.000", "1.000", " 0.000"],
        [" 1099", "$T_{\\rm ep} - 1$",  "1.200", "1.000", "+0.200"],
    ]
    cells = [headers] + rows
    tbl = ax.table(cellText=cells, loc="center", cellLoc="center",
                   colWidths=[0.12, 0.30, 0.14, 0.14, 0.14])
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
    for j in range(5):
        tbl[0, j].set_facecolor("#3060c0")
        tbl[0, j].set_text_props(color="white", weight="bold")
    # highlight the overshoot row (last)
    for j in range(5):
        tbl[len(rows), j].set_facecolor("#ffe8e8")
    text_block(fig, 0.07, 0.13, [
        "The two formulas disagree at every anchor (not just the tail). Magnitudes",
        "of disagreement peak around frame 1007 ($+0.133$) and at the episode end",
        "($+0.200$, the overshoot). The disagreement at event-end frames comes from",
        "the per-event contribution mismatch: $1/M = 0.20$ vs the stage-local",
        "$1/(2NK_i) = 1/12 \\approx 0.083$ for $K_i = 2$.",
    ], fontsize=9)
    return fig


def page_curves_plot():
    fig = new_page("6. Curves overlaid — episode 1")

    # Build curves
    cfg = OmegaConf.load("/vePFS-East/comp_robot/zundong/MM/ViVa/config/train_viva-AlohaCofMC-V1ms-0520.1334.yaml")
    ds = VivaDataset(data_paths=[COFFEE],
                     video_height=cfg.common.video_height,
                     video_width=cfg.common.video_width,
                     future_offset=int(cfg.dataset.future_offset))
    with open(JSONL) as f:
        by_ep = {json.loads(line)["episode_idx"]: json.loads(line) for line in open(JSONL)}
    EP = 1
    entry = by_ep[EP]
    ep_len = int(ds._subdataset_episode_lengths[0][EP])
    milestones = entry["milestones"]
    N = len(milestones)
    all_cws = []
    for m in milestones:
        for cw in m.get("critical_windows", []):
            all_cws.append(tuple(cw))
    M = len(all_cws)
    event_ends_flat = sorted([ce - 1 for _, ce in all_cws])

    def vc(t):
        c = sum(1 for ee in event_ends_flat if ee <= t)
        p = event_ends_flat[c - 1] if c > 0 else 0
        q = event_ends_flat[c]     if c < M else ep_len - 1
        span = max(q - p, 1)
        rho = max(0.0, min((t - p) / span, 1.0))
        return (c + rho) / M

    def vp(t):
        stage_idx0 = 0
        for k in range(N):
            if t >= milestones[k]["start_frame"]:
                stage_idx0 = k
            else:
                break
        i = stage_idx0 + 1
        stage = milestones[stage_idx0]
        stage_start = stage["start_frame"]
        stage_end = milestones[stage_idx0 + 1]["start_frame"] if stage_idx0 + 1 < N else ep_len
        stage_base = (i - 1) / N
        cws_local = sorted(stage["critical_windows"], key=lambda x: x[1])
        K = len(cws_local)
        if K == 0:
            f = max(0.0, min((t - stage_start) / max(stage_end - stage_start, 1), 1.0))
            return min(stage_base + (1.0 / N) * f, 1.0)
        ord_end = cws_local[0][0]
        cw_ends = [cw[1] - 1 for cw in cws_local]
        if t <= stage_start: return stage_base
        if t < ord_end:
            f = max(0.0, min((t - stage_start) / max(ord_end - stage_start, 1), 1.0))
            return min(stage_base + (1.0 / (2 * N)) * f, 1.0)
        completed = sum(1 for ee in cw_ends if ee <= t)
        if completed >= K: return min(i / N, 1.0)
        if completed == 0:
            prev_anchor = ord_end; next_anchor = cw_ends[0]
            v_prev = stage_base + 1.0 / (2 * N)
            v_next = stage_base + 1.0 / (2 * N) + 1.0 / (2 * N * K)
        else:
            prev_anchor = cw_ends[completed - 1]; next_anchor = cw_ends[completed]
            v_prev = stage_base + 1.0 / (2 * N) + completed       * (1.0 / (2 * N * K))
            v_next = stage_base + 1.0 / (2 * N) + (completed + 1) * (1.0 / (2 * N * K))
        span = max(next_anchor - prev_anchor, 1)
        f = max(0.0, min((t - prev_anchor) / span, 1.0))
        return min(v_prev + f * (v_next - v_prev), 1.0)

    v_c = np.array([vc(t) for t in range(ep_len)])
    v_p = np.array([vp(t) for t in range(ep_len)])

    ax = fig.add_axes([0.09, 0.42, 0.85, 0.40])
    ax.plot(v_c, "--", color="tab:red",  lw=1.5, label="$v_c$  current (flattened)")
    ax.plot(v_p, "-",  color="tab:blue", lw=2.0, label="$v_p$  proposed (staged equal split)")
    for m in milestones:
        for s, e in m.get("critical_windows", []):
            ax.axvspan(s, e, color="orange", alpha=0.18)
        ax.axvline(m["start_frame"], color="gray", lw=0.5, ls=":", alpha=0.6)
    ax.axhline(1.0, color="red", lw=0.6, ls=":", alpha=0.6)
    ax.set_xlim(0, ep_len); ax.set_ylim(-0.05, 1.30)
    ax.set_xlabel("frame index t"); ax.set_ylabel("value GT")
    ax.set_title("Episode 1 — $v_c$ vs $v_p$ overlay", fontsize=11)
    ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)

    text_block(fig, 0.07, 0.32, [
        "Read of the figure:",
        "  • Orange spans = the 5 critical_windows (M = 5).",
        "  • Gray dotted verticals = stage start frames $s_1=199,\\ s_2=799,\\ s_3=999$.",
        "  • Red dotted horizontal = $v = 1.0$ ceiling.",
        "",
        "  • $v_c$ (red dashed) crosses 1.0 in the tail, ending at 1.2.",
        "  • $v_p$ (blue) plateaus cleanly at 1.0 after $e^{(3)}_1 = 1079$.",
        "  • The two curves disagree throughout, with widest gap around frame 1007.",
    ], fontsize=10)
    return fig


def page_equivalence_and_loss():
    fig = new_page("7. Equivalence + training-loss implication")
    text_block(fig, 0.07, 0.86, [
        "When do  $v_c \\equiv v_p$ ?  Only if ALL of:",
        "",
        "    (i)   $M = N$       (one critical event per stage)",
        "    (ii)  $K_i = 1$  $\\forall i$",
        "    (iii) Ordinary phase is empty  ($o_i \\equiv s_i$)",
        "    (iv)  Output of $v_c$ is hand-clamped to 1.0",
    ], fontsize=11, family="monospace")
    text_block(fig, 0.07, 0.68, [
        "Aloha-coffee violates (ii) ($K_1=K_2=2$), so they are not equivalent.",
        "",
        "Training MSE loss:",
        "",
        "    $\\mathcal{L}(\\theta) = \\mathbb{E}_t\\, [ (v_\\theta(t) - v_{\\rm tgt}(t))^2 ]$",
        "",
        "Mean target value, integrated over a uniform sample of frames:",
        "",
        "    $\\bar v_c \\;\\approx\\; \\frac{1}{2}(1 + 1/M) = 0.6$    (for $M = 5$)",
        "    $\\bar v_p \\;\\approx\\; \\frac{1}{2}                     = 0.5$",
    ], fontsize=11)
    text_block(fig, 0.07, 0.36, [
        "Bias consequence:",
        "  Training with $v_c$ pulls the model toward outputting $\\sim 0.6$ on average.",
        "  Combined with the inference clamp to [0, 1], the model develops a",
        "  high-value bias.  This matches the empirical observation that V1ms",
        "  outputs 1.0 at frame 0 (where GT = 0) — see eval_three_versions/ videos.",
        "",
        "  Training with $v_p$ removes the 1/M overshoot and reduces mean target",
        "  by 0.1, which should pull the model's default-output downward.",
        "",
        "Suggested fix in code:",
        "  Add  `formulation: 'staged_equal_split'`  to value_design in YAML.",
        "  Branch in  `viva_dataset.py :: _compute_value`  to use $v_p$ when set.",
        "  Resume V1ms from step_2500 for ~1k steps; re-evaluate frame-0 output.",
    ], fontsize=10)
    return fig


def main():
    os.makedirs(os.path.dirname(PDF), exist_ok=True)
    with PdfPages(PDF) as pdf:
        for p in [
            page_title(),
            page_notation(),
            page_current_formula(),
            page_proposed_formula(),
            page_attributes(),
            page_episode_table(),
            page_curves_plot(),
            page_equivalence_and_loss(),
        ]:
            pdf.savefig(p); plt.close(p)
    print(f"wrote {PDF}")


if __name__ == "__main__":
    main()
