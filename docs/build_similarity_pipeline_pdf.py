"""Build the standalone-similarity-module pipeline PDF.

Run:
    python docs/build_similarity_pipeline_pdf.py

Output: docs/similarity_pipeline.pdf
"""
from __future__ import annotations

import os
from datetime import date

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "mathtext.fontset": "cm",
})

OUT = os.path.join(os.path.dirname(__file__), "similarity_pipeline.pdf")
TODAY = date.today().isoformat()

C_BG = "#f4f6fa"
C_BOX = "#dfe6f1"
C_BOX_ACCENT = "#bcd0ee"
C_POS = "#cdebd1"
C_ADJ = "#fce7b4"
C_NEG = "#f5c6c6"
C_EDGE = "#2a3a5e"


def new_page(title: str, subtitle: str | None = None):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.07, 0.955, title, fontsize=18, fontweight="bold", color=C_EDGE)
    if subtitle:
        ax.text(0.07, 0.932, subtitle, fontsize=11, color="#4a5774", style="italic")
    ax.plot([0.07, 0.93], [0.918, 0.918], color=C_EDGE, lw=0.7)
    ax.text(0.93, 0.025, "ViVa - standalone similarity module",
            fontsize=8, color="#7d869a", ha="right")
    ax.text(0.07, 0.025, TODAY, fontsize=8, color="#7d869a")
    return fig, ax


def box(ax, x, y, w, h, text, fc=C_BOX, ec=C_EDGE, fs=10, bold=False):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.012",
                          fc=fc, ec=ec, lw=1.2)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"))


def arrow(ax, x1, y1, x2, y2, text=None, color=C_EDGE, style="->", curve=0.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                        mutation_scale=14, color=color, lw=1.2,
                        connectionstyle=f"arc3,rad={curve}")
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, text,
                ha="center", fontsize=8, color=color)


# ----------------------------------------------------------------------------
# Page 1 - Title + overview
# ----------------------------------------------------------------------------
def page_title(pdf):
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.add_patch(Rectangle((0, 0.62), 1, 0.38, fc=C_BG, ec="none"))
    ax.text(0.5, 0.83, "Similarity Module", ha="center", fontsize=28,
            fontweight="bold", color=C_EDGE)
    ax.text(0.5, 0.78, "Standalone V-sim head trained by within-episode contrastive learning",
            ha="center", fontsize=13, color="#4a5774", style="italic")
    ax.plot([0.2, 0.8], [0.74, 0.74], color=C_EDGE, lw=0.8)
    ax.text(0.5, 0.69, "Pipeline design and implementation reference",
            ha="center", fontsize=11, color="#4a5774")

    ax.text(0.07, 0.55, "What this document covers", fontsize=14,
            fontweight="bold", color=C_EDGE)
    bullets = [
        "1.  Module role - what V-sim is, and why it is a separate module from ViVa.",
        "2.  Two-tower architecture: small image CNN + state MLP, L2-normed cosine.",
        "3.  Ranked within-episode contrastive loss (positive / adjacency / hinge).",
        "4.  Data flow: VivaDataset -> viva_collate_fn -> train_similarity.py -> module.",
        "5.  Configuration and run instructions.",
    ]
    for i, b in enumerate(bullets):
        ax.text(0.09, 0.50 - 0.035 * i, b, fontsize=11, color="#202840")

    ax.text(0.07, 0.30, "Files", fontsize=14, fontweight="bold", color=C_EDGE)
    files = [
        ("similarity_model.py", "SimilarityModule (CNN image encoder + state MLP + loss)."),
        ("train_similarity.py", "Standalone trainer. Independent of viva_model.py / train.py."),
        ("config/train_similarity.yaml", "Hyperparameters and dataset wiring."),
        ("viva_dataset.py", "Source of milestone_image, milestone_state, neg_states, adjacency."),
    ]
    for i, (f, desc) in enumerate(files):
        ax.text(0.09, 0.255 - 0.030 * i, f, fontsize=10.5, color="#101830",
                family="monospace", fontweight="bold")
        ax.text(0.40, 0.255 - 0.030 * i, desc, fontsize=10, color="#3a445c")

    ax.text(0.07, 0.10, "Generated:  " + TODAY, fontsize=9, color="#7d869a")
    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
# Page 2 - Role / motivation
# ----------------------------------------------------------------------------
def page_motivation(pdf):
    fig, ax = new_page("1.  Module role",
                       "Why V-sim lives in its own module, separate from ViVaModel")
    body = (
        "The main ViVa diffusion model predicts a proprio future-state and a "
        "scalar value (staged V-time / V-sim ramp). That ramp is a coarse "
        "progress signal: it grows over time but carries no information about "
        "WHAT the robot is doing or how close the current observation is to the "
        "next milestone configuration.\n\n"
        "The similarity module fills that gap. It is a separate, independently "
        "trained network that scores how close a (milestone_image, state) pair "
        "is to a true milestone-completion pair. Its output is a perceptually-"
        "anchored V-sim signal that can be consumed at inference time by any "
        "downstream component (planner, value estimator, evaluator) without "
        "needing the heavy WAN diffusion graph.\n\n"
        "Design contract:\n"
        "  - Inputs:  milestone_image  and  state vector (proprio).\n"
        "  - Output:  scalar similarity in [-1, 1].\n"
        "  - For a matching (same-time-index) pair the output is continuous, "
        "smoothly varying with proximity to the milestone.\n"
        "  - For non-matching pairs the output is strictly below a fixed margin "
        "(strong constraint).\n"
        "  - Within the same stage, states closer to the milestone frame must "
        "receive higher similarity (monotonic ranking by adjacency).\n"
        "  - All negatives come from the SAME episode as the positive (no cross-"
        "episode mixing)."
    )
    ax.text(0.07, 0.86, body, fontsize=10.5, color="#202840",
            wrap=True, va="top", linespacing=1.45)
    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
# Page 3 - Architecture
# ----------------------------------------------------------------------------
def page_architecture(pdf):
    fig, ax = new_page("2.  Two-tower architecture",
                       "SimilarityModule (similarity_model.py) - light, standalone, no WAN dependency")
    # Image tower (top branch)
    box(ax, 0.07, 0.78, 0.18, 0.05, "milestone_image\n[B, 3, H, W]", fc=C_BOX_ACCENT)
    box(ax, 0.30, 0.78, 0.20, 0.05, "ImageEncoder\n4-stage CNN + GroupNorm", fc=C_BOX)
    box(ax, 0.55, 0.78, 0.18, 0.05, "AdaptiveAvgPool\n+ Linear", fc=C_BOX)
    box(ax, 0.78, 0.78, 0.15, 0.05, "L2-norm\n-> [B, D]", fc=C_BOX, bold=True)
    arrow(ax, 0.25, 0.805, 0.30, 0.805)
    arrow(ax, 0.50, 0.805, 0.55, 0.805)
    arrow(ax, 0.73, 0.805, 0.78, 0.805)

    # State tower (bottom branch)
    box(ax, 0.07, 0.66, 0.18, 0.05,
        "milestone_state\nfuture_state\nneg_states", fc=C_BOX_ACCENT, fs=9)
    box(ax, 0.30, 0.66, 0.20, 0.05, "StateEncoder\n3-layer MLP", fc=C_BOX)
    box(ax, 0.55, 0.66, 0.18, 0.05, "Linear\n-> embed_dim", fc=C_BOX)
    box(ax, 0.78, 0.66, 0.15, 0.05, "L2-norm\n-> [.., D]", fc=C_BOX, bold=True)
    arrow(ax, 0.25, 0.685, 0.30, 0.685)
    arrow(ax, 0.50, 0.685, 0.55, 0.685)
    arrow(ax, 0.73, 0.685, 0.78, 0.685)

    # Cosine similarity gate
    box(ax, 0.36, 0.49, 0.28, 0.06,
        "cosine similarity\n$s = \\mathbf{e}_{img} \\cdot \\mathbf{e}_{state}$",
        fc=C_BOX_ACCENT, bold=True)
    arrow(ax, 0.85, 0.78, 0.50, 0.55, curve=-0.2)
    arrow(ax, 0.85, 0.66, 0.50, 0.55, curve=0.2)

    # Output description
    box(ax, 0.20, 0.34, 0.60, 0.10,
        "scalar similarity per pair  (-1 ... +1)\nsupervised by the ranked loss (next page)",
        fc=C_BG, fs=10.5)
    arrow(ax, 0.50, 0.49, 0.50, 0.44)

    # Side notes
    ax.text(0.07, 0.26, "Notes", fontsize=12, fontweight="bold", color=C_EDGE)
    notes = [
        "- ImageEncoder: 4 Conv-GN-GELU blocks (stride 2 each)  ->  AdaptiveAvgPool  ->  Linear  ->  L2-norm.",
        "- StateEncoder: 14 -> hidden -> hidden -> embed_dim  ->  L2-norm. Shared weights for all state inputs.",
        "- Both towers output L2-normalized vectors of length embed_dim (default 128).",
        "- No WAN VAE dependency. Total params ~0.3 M (depends on base_ch / embed_dim).",
        "- Outputs are exactly cosine similarities in [-1, 1].",
    ]
    for i, n in enumerate(notes):
        ax.text(0.08, 0.225 - 0.024 * i, n, fontsize=10, color="#202840")

    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
# Page 4 - Loss
# ----------------------------------------------------------------------------
def page_loss(pdf):
    fig, ax = new_page("3.  Ranked within-episode contrastive loss",
                       "Three pair types, active only on critical-step samples with real milestones")

    # ----- Pair-type cards -----
    box(ax, 0.06, 0.74, 0.28, 0.13,
        "(1)  Strong positive\n\nsim(image$_i$, milestone_state$_i$)\n-> target = 1.0",
        fc=C_POS, fs=10)
    box(ax, 0.36, 0.74, 0.28, 0.13,
        "(2)  In-stage ranked\n\nsim(image$_i$, future_state$_i$)\n-> target = adjacency$_i$",
        fc=C_ADJ, fs=10)
    box(ax, 0.66, 0.74, 0.28, 0.13,
        "(3)  Same-episode negative\n\nsim(image$_i$, neg_state$_{i,k}$)\n< sim_neg_margin",
        fc=C_NEG, fs=10)

    # ----- Equations -----
    ax.text(0.07, 0.69, "Per-sample components (averaged over the masked subset)",
            fontsize=11.5, fontweight="bold", color=C_EDGE)

    eq_y = 0.60
    eqs = [
        (r"$\mathcal{L}_{pos} \;=\; \mathsf{MSE}\,(\, \mathbf{e}^{img}_i \cdot \mathbf{e}^{ms}_i ,\; 1.0\,)$",
         "Pulls matching milestone-image / milestone-state to maximum similarity."),
        (r"$\mathcal{L}_{adj} \;=\; \mathsf{MSE}\,(\, \mathbf{e}^{img}_i \cdot \mathbf{e}^{fs}_i ,\; \alpha_i\,) ,\quad "
         r"\alpha_i = \max(0,\; 1 - |t_{fut}-t_{ms}|/L_{stage})$",
         "Continuous ranking: closer future_frame to milestone_frame -> higher target."),
        (r"$\mathcal{L}_{neg} \;=\; \frac{1}{K}\sum_{k=1}^{K} [\, \mathsf{ReLU}(\, \mathbf{e}^{img}_i \cdot \mathbf{e}^{ns}_{i,k} - \tau_-\,)\,]^{2}$",
         "Hard hinge: same-episode out-of-stage states must score below the margin tau_-."),
    ]
    for i, (eq, desc) in enumerate(eqs):
        ax.text(0.09, eq_y - 0.12 * i, eq, fontsize=12.5, color="#101830")
        ax.text(0.09, eq_y - 0.12 * i - 0.04, desc, fontsize=9.8, color="#3a445c",
                style="italic")

    # Total
    box(ax, 0.06, 0.16, 0.88, 0.07,
        r"$\mathcal{L}_{total} \;=\; \mathcal{L}_{pos} \;+\; \mathcal{L}_{adj} \;+\; \mathcal{L}_{neg}$",
        fc=C_BG, fs=13.5, bold=True)
    ax.text(0.07, 0.115,
            "Active mask:  is_critical  AND  has_milestone   "
            "(samples failing the mask are skipped entirely).",
            fontsize=10, color="#3a445c")
    ax.text(0.07, 0.09,
            "Standalone training: only L_total is optimized. No coupling to ViVa diffusion losses.",
            fontsize=10, color="#3a445c")

    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
# Page 5 - Data flow
# ----------------------------------------------------------------------------
def page_dataflow(pdf):
    fig, ax = new_page("4.  End-to-end data flow",
                       "VivaDataset -> viva_collate_fn -> train_similarity.py -> SimilarityModule")

    stages = [
        (0.05, "VivaDataset.__getitem__\n(viva_dataset.py)"),
        (0.27, "viva_collate_fn\n(batch tensors)"),
        (0.50, "train_similarity.py\n(standalone loop)"),
        (0.74, "SimilarityModule\n.compute_loss"),
    ]
    for x, t in stages:
        box(ax, x, 0.78, 0.19, 0.08, t, fc=C_BOX, fs=9.5)
    for i in range(3):
        x1 = stages[i][0] + 0.19
        x2 = stages[i + 1][0]
        arrow(ax, x1, 0.82, x2, 0.82)

    fields = [
        (0.05, [
            "milestone_image  [3,H,W]",
            "milestone_state  [14]",
            "future_state     [14]",
            "neg_states       [K,14]",
            "adjacency        scalar",
            "is_critical      bool",
            "has_milestone    bool",
        ]),
        (0.27, [
            "stacked along batch:",
            "milestone_image  [B,3,H,W]",
            "milestone_state  [B,14]",
            "future_state     [B,14]",
            "neg_states       [B,K,14]",
            "adjacency        [B]",
            "is_critical      [B]",
            "has_milestone    [B]",
        ]),
        (0.50, [
            ".to(device, float32)",
            "mask = is_critical &",
            "       has_milestone",
            "if mask.sum() < 1:",
            "    skip batch",
            "out = module.compute_loss(",
            "        ms_img, ms_st,",
            "        fs, ns, adj, mask)",
            "out['loss'].backward()",
        ]),
        (0.74, [
            "encode image (CNN)",
            "encode states (MLP)",
            "compute sim_ms, sim_fs,",
            "        sim_ns",
            "L_pos = MSE(sim_ms, 1)",
            "L_adj = MSE(sim_fs, adj)",
            "L_neg = ReLU(sim_ns-tau)^2",
            "return  L_pos + L_adj +",
            "        L_neg",
        ]),
    ]
    for x, items in fields:
        for i, it in enumerate(items):
            ax.text(x + 0.005, 0.72 - 0.025 * i, "- " + it, fontsize=8.5,
                    color="#202840", family="monospace")

    # Sampling rule
    ax.text(0.07, 0.36, "Same-episode negative-frame sampling (in __getitem__)",
            fontsize=11.5, fontweight="bold", color=C_EDGE)
    sampler = (
        "Look up the milestone JSONL for the current episode_idx and find the current stage:\n"
        "    stage_start  =  pairs[stage_idx][0]\n"
        "    stage_end    =  pairs[stage_idx+1][0]   (or episode_length for the last stage)\n"
        "    valid_neg    =  { f in [0, episode_length) :  f < stage_start  OR  f >= stage_end }\n"
        "    neg_frames   =  np.random.choice(valid_neg, size=K, replace=fallback)\n"
        "    neg_states_k =  load the proprio state at each chosen frame, SAME episode only."
    )
    ax.text(0.08, 0.33, sampler, fontsize=9.5, color="#202840",
            family="monospace", va="top", linespacing=1.5)

    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
# Page 6 - Config / run
# ----------------------------------------------------------------------------
def page_config(pdf):
    fig, ax = new_page("5.  Configuration & run",
                       "config/train_similarity.yaml + python train_similarity.py")

    rows = [
        ("training.embed_dim", "128",
         "Output dimension of both towers (image / state). Larger = more capacity."),
        ("training.base_ch", "32",
         "ImageEncoder base channel width. Doubles each conv stage."),
        ("training.neg_margin", "0.3",
         "Hinge margin tau_-. Same-episode negatives are penalized if sim > tau_-."),
        ("training.batch_size", "32",
         "Larger batches give more critical-step samples per step (M)."),
        ("training.learning_rate", "1e-4",
         "AdamW. weight_decay=0.01, grad_clip_norm=1.0 by default."),
        ("dataset.num_neg_states", "4",
         "K negatives per sample, drawn from out-of-stage frames in the same episode."),
        ("dataset.milestones_jsonl", "(REQUIRED)",
         "Without it, has_milestone is False everywhere and training does nothing."),
    ]
    y = 0.85
    ax.text(0.06, y, "Key", fontsize=11, fontweight="bold", color=C_EDGE)
    ax.text(0.45, y, "Default", fontsize=11, fontweight="bold", color=C_EDGE)
    ax.text(0.56, y, "Effect", fontsize=11, fontweight="bold", color=C_EDGE)
    ax.plot([0.05, 0.94], [y - 0.012, y - 0.012], color=C_EDGE, lw=0.6)
    for i, (k, d, desc) in enumerate(rows):
        yy = y - 0.045 - 0.045 * i
        ax.text(0.06, yy, k, fontsize=9.5, family="monospace", color="#101830")
        ax.text(0.45, yy, d, fontsize=9.5, family="monospace", color="#202840")
        ax.text(0.56, yy, desc, fontsize=9.5, color="#202840", wrap=True)

    ax.text(0.06, 0.45, "Run", fontsize=12, fontweight="bold", color=C_EDGE)
    ax.text(0.07, 0.42,
            "python train_similarity.py --config config/train_similarity.yaml",
            fontsize=10.5, family="monospace", color="#101830")
    ax.text(0.07, 0.395,
            "python train_similarity.py --config <cfg> --resume <ckpt>",
            fontsize=10.5, family="monospace", color="#101830")

    ax.text(0.06, 0.34, "Independence from the main ViVa model", fontsize=12,
            fontweight="bold", color=C_EDGE)
    indep = (
        "- viva_model.py and train.py are untouched - the main ViVa pipeline runs as before "
        "(2-task: future_state + value), with no extra parameters and no contrastive code path.\n"
        "- VivaDataset still emits milestone_image, milestone_state, neg_states, adjacency, "
        "has_milestone fields; the main trainer just ignores them.\n"
        "- The similarity module loads/saves its own checkpoints under "
        "system.checkpoint_dir (default ./checkpoints/similarity)."
    )
    ax.text(0.07, 0.315, indep, fontsize=10, color="#202840",
            va="top", linespacing=1.45, wrap=True)

    ax.text(0.06, 0.14, "Inference", fontsize=12, fontweight="bold", color=C_EDGE)
    ax.text(0.07, 0.115,
            "from similarity_model import SimilarityModule",
            fontsize=10, family="monospace", color="#101830")
    ax.text(0.07, 0.095,
            "sim = SimilarityModule(embed_dim=128).cuda()",
            fontsize=10, family="monospace", color="#101830")
    ax.text(0.07, 0.075,
            "sim.load_state_dict(torch.load(ckpt)['model'])",
            fontsize=10, family="monospace", color="#101830")
    ax.text(0.07, 0.055,
            "score = sim.similarity(image, state)   # [B] in [-1, 1]",
            fontsize=10, family="monospace", color="#101830")

    pdf.savefig(fig); plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    with PdfPages(OUT) as pdf:
        page_title(pdf)
        page_motivation(pdf)
        page_architecture(pdf)
        page_loss(pdf)
        page_dataflow(pdf)
        page_config(pdf)
    print(f"Wrote: {OUT}")


if __name__ == "__main__":
    main()
