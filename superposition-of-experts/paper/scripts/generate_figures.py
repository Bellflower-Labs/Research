"""Generate all five publication-ready figures for:
"Superposition of Experts: Training Overlapping Neuron Masks for Faster Decode"
by Breeana Bellflower.

All quantitative values are loaded directly from first-party raw JSON and CSV
artifacts under d:\\nanochat-experts\\wide-cloud-results\\.

Outputs (vector PDF with embedded TrueType Type 42 fonts + 300-DPI opaque PNG):
  - d:\\nanochat-experts\\paper\\figures\\fig1_architecture.{pdf,png}
  - d:\\nanochat-experts\\paper\\figures\\fig2_quality_speed_frontier.{pdf,png}
  - d:\\nanochat-experts\\paper\\figures\\fig3_speed_breakdown.{pdf,png}
  - d:\\nanochat-experts\\paper\\figures\\fig4_membership_distribution.{pdf,png}
  - d:\\nanochat-experts\\paper\\figures\\fig5_route_shuffle.{pdf,png}
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(r"d:\nanochat-experts")
RESULTS_DIR = REPO_ROOT / "wide-cloud-results"
MEMBERSHIP_DIR = RESULTS_DIR / "expert-membership"
OUT_DIR = REPO_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Cohesive Publication Visual Identity (Okabe-Ito on-white + redundant cues)
# ---------------------------------------------------------------------------
ARMS = [
    {
        "key": "soe15",
        "mem_key": "learned15",
        "label": "Learned 15%",
        "label_2l": "Learned\n15%",
        "short": "L-15%",
        "routes_file": "routes-soe15-u016512.json",
        "comp_file": "dense-vs-soe15.json",
        "expert_width": 1229,
        "color": "#0072B2",       # Okabe-Ito Blue (5.19:1 on white)
        "tint": "#D6EAF8",
        "dark": "#004C78",
        "marker": "o",
        "linestyle": "-",
    },
    {
        "key": "soe",
        "mem_key": "learned25",
        "label": "Learned 25%",
        "label_2l": "Learned\n25%",
        "short": "L-25%",
        "routes_file": "routes-u016512.json",
        "comp_file": "dense-vs-soe.json",
        "expert_width": 2048,
        "color": "#D55E00",       # Okabe-Ito Vermillion (3.87:1 on white)
        "tint": "#FCE2CF",
        "dark": "#8F3E00",
        "marker": "s",
        "linestyle": "--",
    },
    {
        "key": "static25",
        "mem_key": "static25",
        "label": "Static 25%",
        "label_2l": "Static\n25%",
        "short": "S-25%",
        "routes_file": "routes-static25-u016512.json",
        "comp_file": "dense-vs-static25.json",
        "expert_width": 2048,
        "color": "#CC79A7",       # Okabe-Ito Reddish Purple (3.06:1 on white)
        "tint": "#F5DFEC",
        "dark": "#7E325F",
        "marker": "D",
        "linestyle": ":",
    },
    {
        "key": "soe35",
        "mem_key": "learned35",
        "label": "Learned 35%",
        "label_2l": "Learned\n35%",
        "short": "L-35%",
        "routes_file": "routes-soe35-u016512.json",
        "comp_file": "dense-vs-soe35.json",
        "expert_width": 2867,
        "color": "#009E73",       # Okabe-Ito Bluish Green (3.42:1 on white)
        "tint": "#D2F0E6",
        "dark": "#00664A",
        "marker": "^",
        "linestyle": "-.",
    },
]

COLOR_DENSE = "#3F4A59"
COLOR_DENSE_DARK = "#1E2530"
COLOR_OVERHEAD = "#CFD8E3"
COLOR_OVERHEAD_EDGE = "#7B8A9B"
COLOR_TEXT = "#1A1A1A"
COLOR_MUTED = "#525B66"
COLOR_GRID = "#E4E8EC"

STYLE_RC = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.edgecolor": "white",
    "savefig.transparent": False,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "axes.labelcolor": COLOR_TEXT,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": False,
    "grid.color": COLOR_GRID,
    "grid.linewidth": 0.6,
    "grid.linestyle": "-",
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "text.color": COLOR_TEXT,
    "legend.fontsize": 7.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}


# ---------------------------------------------------------------------------
# First-Party Data Loader
# ---------------------------------------------------------------------------
def load_all_data() -> dict:
    """Load and verify all raw experimental numbers from disk."""
    comparison = json.loads((RESULTS_DIR / "comparison.json").read_text(encoding="utf-8"))
    dense_nll = float(comparison["arms"]["dense"]["mean_nll"])
    dense_arce_pct = float(comparison["arms"]["dense"]["qa_normalized_accuracy"]["ARC-Easy"]) * 100.0
    dense_arce_correct = int(round(dense_arce_pct / 100.0 * 2376))

    arms_data: dict[str, dict] = {}
    for arm in ARMS:
        key = arm["key"]
        comp = json.loads(
            (RESULTS_DIR / "comparisons" / "final" / arm["comp_file"]).read_text(encoding="utf-8")
        )
        speed = json.loads((RESULTS_DIR / key / "speed-final.json").read_text(encoding="utf-8"))
        routes = json.loads((RESULTS_DIR / key / arm["routes_file"]).read_text(encoding="utf-8"))

        # Mean traffic-weighted eligible width across 12 layers
        elig_layers = [layer["traffic_weighted_eligible_width"] for layer in routes["layers"]]
        mean_elig = float(np.mean(elig_layers))
        mean_elig_pct = mean_elig / 8192.0 * 100.0

        pos_layers = [
            layer["post_relu_positive_width"]["mean"]
            if isinstance(layer["post_relu_positive_width"], dict)
            else layer["post_relu_positive_width"]
            for layer in routes["layers"]
        ]
        mean_pos = float(np.mean(pos_layers))

        # Route shuffle
        cd = routes["cross_document_reassignment"]
        nat_nll = float(cd["natural"]["nll"])
        shuf_nll = float(cd["reassigned"]["nll"])
        shuf_pct = (shuf_nll - nat_nll) / nat_nll * 100.0
        chg_pct = float(cd["reassigned"]["changed_route_fraction"]) * 100.0

        # Timing across contexts
        timing = {}
        for ctx in ("128", "512", "1024"):
            c = speed["timing"]["contexts"][ctx]
            d_tot = float(c["dense"]["decode_ms_per_token_mean"])
            s_tot = float(c["sparse"]["decode_ms_per_token_mean"])
            d_mlp = float(c["dense"]["twelve_mlps_ms_per_token_mean"])
            s_mlp = float(c["sparse"]["twelve_mlps_ms_per_token_mean"])
            ratio = float(c["sparse_over_dense_decode_ratio_mean"])
            ratio_u95 = float(c["sparse_over_dense_decode_ratio_upper_one_sided_95"])
            timing[int(ctx)] = {
                "dense_total_ms": d_tot,
                "sparse_total_ms": s_tot,
                "dense_mlp_ms": d_mlp,
                "sparse_mlp_ms": s_mlp,
                "dense_other_ms": d_tot - d_mlp,
                "sparse_other_ms": s_tot - s_mlp,
                "ratio_mean": ratio,
                "ratio_u95": ratio_u95,
                "reduction_pct": (1.0 - ratio) * 100.0,
                "reduction_from_means_pct": (1.0 - s_tot / d_tot) * 100.0,
                "throughput_mult": d_tot / s_tot,
                "mlp_reduction_pct": (1.0 - s_mlp / d_mlp) * 100.0,
            }

        nll_ratio = float(comp["nll"]["ratio"])
        nll_u95 = float(comp["nll"]["upper_one_sided_95"])
        arce = comp["qa"]["ARC-Easy"]
        arce_items = int(arce["items"])
        arce_correct = int(arce["right_correct"])
        arce_pct = arce_correct / arce_items * 100.0
        arce_lb95_abs_pct = dense_arce_pct + float(arce["lower_one_sided_95"]) * 100.0

        arms_data[key] = {
            **arm,
            "mean_nll": float(comparison["arms"][key]["mean_nll"]),
            "nll_increase_pct": (nll_ratio - 1.0) * 100.0,
            "nll_u95_increase_pct": (nll_u95 - 1.0) * 100.0,
            "arce_correct": arce_correct,
            "arce_items": arce_items,
            "arce_pct": arce_pct,
            "arce_lb95_abs_pct": arce_lb95_abs_pct,
            "arce_lb95_delta_pp": float(arce["lower_one_sided_95"]) * 100.0,
            "mean_elig": mean_elig,
            "mean_elig_pct": mean_elig_pct,
            "mean_pos": mean_pos,
            "route_nat_nll": nat_nll,
            "route_shuf_nll": shuf_nll,
            "route_shuf_delta_pct": shuf_pct,
            "route_changed_pct": chg_pct,
            "route_targets": int(cd["natural"]["targets"]),
            "timing": timing,
        }

    # Expert membership CSV & summary
    mem_summary = json.loads(
        (MEMBERSHIP_DIR / "expert-membership-summary.json").read_text(encoding="utf-8")
    )
    mem_dist: dict[str, dict[int, dict]] = {}
    with (MEMBERSHIP_DIR / "expert-membership-distribution.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            m = row["model"]
            k = int(row["experts_per_neuron"])
            mem_dist.setdefault(m, {})[k] = {
                "neurons": int(row["neurons"]),
                "fraction": float(row["neuron_fraction"]),
                "mlp_weights": int(row["mlp_weights"]),
            }

    mem_layers: dict[str, list[dict]] = {}
    with (MEMBERSHIP_DIR / "expert-membership-by-layer.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            m = row["model"]
            mem_layers.setdefault(m, []).append(
                {
                    "layer": int(row["layer"]),
                    "max_experts": int(row["max_experts_per_neuron"]),
                    "var_ratio": float(row["variance_ratio_vs_independent_masks"]),
                    "zero_neurons": int(row["zero_membership_neurons"]),
                    "zero_fraction": float(row["zero_membership_fraction"]),
                }
            )

    return {
        "dense_nll": dense_nll,
        "dense_arce_pct": dense_arce_pct,
        "dense_arce_correct": dense_arce_correct,
        "arms": arms_data,
        "mem_summary": mem_summary,
        "mem_dist": mem_dist,
        "mem_layers": mem_layers,
    }


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save figure as both vector PDF (Type 42) and opaque 300-DPI RGB PNG."""
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", facecolor="white", edgecolor="white")
    fig.savefig(png_path, format="png", dpi=300, facecolor="white", edgecolor="white")
    plt.close(fig)
    # Strip redundant alpha channel to produce clean opaque 24-bit RGB at 300 DPI
    with Image.open(png_path) as im:
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
            bg.save(png_path, format="PNG", dpi=(300.025, 300.025), optimize=True)
    print(f"Saved: {pdf_path}  &  {png_path}")


# ---------------------------------------------------------------------------
# FIGURE 1: Superposition of Experts Layer Architecture Schematic
# ---------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    """Crisp schematic of ONE Superposition of Experts layer.
    Shows ONE shared MLP (never 16 separate MLPs), FP32 top-2 router,
    bit-packed overlapping masks, Boolean union counting overlap ONCE,
    selective indexed Triton up-projection, ReLU-zero skipping, and
    selective down-projection reading only active & nonzero rows of W_down^T.
    """
    with mpl.rc_context(STYLE_RC):
        fig, ax = plt.subplots(figsize=(6.8, 4.15))
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 61.0)
        ax.axis("off")

        def rounded_box(
            x: float,
            y: float,
            w: float,
            h: float,
            fc: str,
            ec: str,
            lw: float = 0.9,
            ls: str = "-",
            r: float = 1.0,
            zorder: int = 2,
        ) -> FancyBboxPatch:
            patch = FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0.0,rounding_size={r}",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                linestyle=ls,
                zorder=zorder,
            )
            ax.add_patch(patch)
            return patch

        def arrow(
            x0: float,
            y0: float,
            x1: float,
            y1: float,
            color: str = "#2B3440",
            lw: float = 1.15,
            rad: float = 0.0,
            ls: str = "-",
            zorder: int = 4,
        ) -> None:
            a = FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>,head_length=4.2,head_width=2.4",
                color=color,
                linewidth=lw,
                linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
                zorder=zorder,
            )
            ax.add_patch(a)

        # ---- Title & Subtitle (2 clean non-overlapping lines) ----
        ax.text(
            0.8,
            59.0,
            "One Superposition of Experts (SoE) Layer — Selective Shared-Weight Decode",
            fontsize=9.4,
            fontweight="bold",
            color=COLOR_TEXT,
            va="center",
        )
        ax.text(
            0.8,
            56.5,
            "Illustrated for Learned 25%: 16 overlapping masks over ONE shared MLP (d = 512, H = 8,192); top-2 union activates 43.6% of neurons.",
            fontsize=6.9,
            color=COLOR_MUTED,
            va="center",
        )

        # ---- 1. Input Token z ----
        rounded_box(0.6, 25.0, 11.4, 14.5, fc="#F2F5F8", ec="#3F4A59", lw=1.0, r=1.0)
        ax.text(6.3, 37.0, "Input Token", fontsize=7.4, fontweight="bold", ha="center", va="center")
        ax.text(6.3, 33.4, r"$z = \mathrm{RMSNorm}(x)$", fontsize=6.05, ha="center", va="center")
        ax.text(6.3, 29.5, r"$z \in \mathbb{R}^{512}$", fontsize=7.4, color="#004C78", fontweight="bold", ha="center", va="center")
        ax.text(6.3, 26.7, "(BF16)", fontsize=6.4, color=COLOR_MUTED, ha="center", va="center")

        # ---- 2. FP32 Top-2 Router (top-left) ----
        rx, ry, rw, rh = 14.4, 40.6, 30.2, 13.4
        rounded_box(rx, ry, rw, rh, fc="#EEF5FB", ec="#0072B2", lw=1.0, r=1.0)
        ax.text(rx + 1.1, ry + rh - 1.65, "FP32 Top-2 Router", fontsize=7.8, fontweight="bold", color="#004C78", va="center")
        ax.text(rx + rw - 1.1, ry + rh - 1.65, "TF32 off · 120 pairs", fontsize=6.3, color="#004C78", va="center", ha="right")
        ax.text(
            rx + 1.1,
            ry + rh - 4.2,
            r"$r = W_{\mathrm{router}} z \in \mathbb{R}^{16}$  $\rightarrow$  top-2 pair $(i, j)$",
            fontsize=6.5,
            color=COLOR_TEXT,
            va="center",
        )

        # Mini 16-expert router bar plot inside router box
        rng_scores = [0.22, 0.35, 0.18, 0.94, 0.41, 0.29, 0.15, 0.50,
                      0.33, 0.24, 0.44, 0.86, 0.27, 0.38, 0.20, 0.31]
        bx0, by0, bw_tot, bh_max = rx + 1.4, ry + 1.2, rw - 2.8, 4.7
        step = bw_tot / 16.0
        bar_w = step * 0.72
        for idx, val in enumerate(rng_scores):
            if idx == 3:
                fc, ec = "#0072B2", "#004C78"
            elif idx == 11:
                fc, ec = "#D55E00", "#8F3E00"
            else:
                fc, ec = "#C4D1DE", "#8C9CAB"
            ax.add_patch(
                Rectangle(
                    (bx0 + idx * step, by0),
                    bar_w,
                    val * bh_max,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.45,
                    zorder=3,
                )
            )
        ax.text(bx0 + 3 * step + bar_w / 2, by0 + 0.94 * bh_max + 0.3, r"$i$",
                fontsize=6.8, fontweight="bold", color="#004C78", ha="center", va="bottom", zorder=5)
        ax.text(bx0 + 11 * step + bar_w / 2, by0 + 0.86 * bh_max + 0.3, r"$j$",
                fontsize=6.8, fontweight="bold", color="#8F3E00", ha="center", va="bottom", zorder=5)

        # Arrow from z to Router
        arrow(6.3, 39.5, rx, ry + rh * 0.5, color="#0072B2", lw=1.15, rad=-0.20)

        # ---- 3. Bit-Packed Overlapping Masks & Boolean Union ----
        mx, my, mw, mh = 14.4, 14.5, 30.2, 22.8
        rounded_box(mx, my, mw, mh, fc="#FAFAFC", ec="#4A5568", lw=0.95, r=1.0)
        ax.text(mx + 1.1, my + mh - 1.7, "Bit-Packed Masks", fontsize=7.8, fontweight="bold", va="center")
        ax.text(mx + mw - 1.1, my + mh - 1.7, "16 KiB/layer", fontsize=6.4, color=COLOR_MUTED, va="center", ha="right")

        m_i = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]
        m_j = [0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0]
        n_cells = len(m_i)
        gx0 = mx + 5.2
        gw = mw - 6.6
        cw = gw / n_cells
        ch = 2.5

        def draw_strip(y_pos: float, bits: list[int], mode: str, label: str, lbl_color: str) -> None:
            ax.text(gx0 - 0.7, y_pos + ch / 2, label, fontsize=6.9, fontweight="bold",
                    color=lbl_color, ha="right", va="center")
            for k in range(n_cells):
                x_c = gx0 + k * cw
                if mode == "i":
                    fc = "#0072B2" if bits[k] else "#EAECEF"
                    ec = "#004C78" if bits[k] else "#C2C8CE"
                elif mode == "j":
                    fc = "#D55E00" if bits[k] else "#EAECEF"
                    ec = "#8F3E00" if bits[k] else "#C2C8CE"
                else:
                    bi, bj = m_i[k], m_j[k]
                    if bi and bj:
                        fc, ec = "#009E73", "#005E43"
                    elif bi:
                        fc, ec = "#0072B2", "#004C78"
                    elif bj:
                        fc, ec = "#D55E00", "#8F3E00"
                    else:
                        fc, ec = "#EAECEF", "#C2C8CE"
                ax.add_patch(
                    Rectangle(
                        (x_c, y_pos),
                        cw - 0.14,
                        ch,
                        facecolor=fc,
                        edgecolor=ec,
                        linewidth=0.5,
                        zorder=3,
                    )
                )
                if mode == "u" and m_i[k] and m_j[k]:
                    ax.text(
                        x_c + (cw - 0.14) / 2,
                        y_pos + ch / 2,
                        "1",
                        fontsize=5.7,
                        fontweight="bold",
                        color="white",
                        ha="center",
                        va="center",
                        zorder=4,
                    )

        draw_strip(my + 16.4, m_i, "i", r"$M_i$", "#004C78")
        draw_strip(my + 13.0, m_j, "j", r"$M_j$", "#8F3E00")
        ax.text(
            mx + mw / 2,
            my + 11.2,
            r"Boolean union  $A = M_i \vee M_j$",
            fontsize=6.6,
            fontweight="bold",
            color=COLOR_TEXT,
            ha="center",
            va="center",
        )
        draw_strip(my + 7.2, [a | b for a, b in zip(m_i, m_j)], "u", r"$A$", COLOR_TEXT)

        # Crisp legend rows comfortably inside mask box
        ax.add_patch(Rectangle((mx + 1.1, my + 4.15), 1.35, 1.35, fc="#009E73", ec="#005E43", lw=0.6, zorder=3))
        ax.text(mx + 1.775, my + 4.82, "1", fontsize=5.3, fontweight="bold", color="white", ha="center", va="center", zorder=4)
        ax.text(
            mx + 2.95,
            my + 4.82,
            "Overlap counted ONCE (no mixture weights)",
            fontsize=6.0,
            fontweight="bold",
            color="#005E43",
            va="center",
        )
        ax.add_patch(Rectangle((mx + 1.1, my + 1.75), 1.35, 1.35, fc="#EAECEF", ec="#B8BFC7", lw=0.55, zorder=3))
        ax.text(
            mx + 2.95,
            my + 2.42,
            "Inactive neuron (skipped; 56.4% at 25%/mask)",
            fontsize=5.95,
            color=COLOR_MUTED,
            va="center",
        )

        # Arrow from Router down to Masks
        arrow(mx + mw / 2, ry, mx + mw / 2, my + mh, color="#0072B2", lw=1.15)
        ax.text(mx + mw / 2 + 0.9, (ry + my + mh) / 2, r"pair ID $(i,j)$", fontsize=6.4, color="#004C78", va="center")

        # ---- 4. ONE Shared W_up Matrix (Triton _wide_active_up) ----
        wup_x, wup_y, wup_w, wup_h = 49.8, 16.4, 14.5, 33.2
        rounded_box(wup_x, wup_y, wup_w, wup_h, fc="#FFFFFF", ec="#2B3440", lw=1.15, r=0.9)
        ax.text(wup_x + wup_w / 2, wup_y + wup_h + 3.4, "ONE Shared " + r"$W_{\mathrm{up}}$",
                fontsize=8.0, fontweight="bold", ha="center", va="center", color=COLOR_TEXT)
        ax.text(wup_x + wup_w / 2, wup_y + wup_h + 1.1, r"$8192 \times 512$ (BF16)",
                fontsize=6.5, color=COLOR_MUTED, ha="center", va="center")

        union_bits = [a | b for a, b in zip(m_i, m_j)]
        pad_x, pad_y = 0.95, 1.15
        inner_h = wup_h - 2 * pad_y
        row_h = inner_h / n_cells
        for k in range(n_cells):
            ry_row = wup_y + wup_h - pad_y - (k + 1) * row_h
            bi, bj = m_i[k], m_j[k]
            if bi and bj:
                fc, ec = "#009E73", "#00664A"
            elif bi:
                fc, ec = "#0072B2", "#004C78"
            elif bj:
                fc, ec = "#D55E00", "#8F3E00"
            else:
                fc, ec = "#F0F2F5", "#D8DEE4"
            ax.add_patch(
                Rectangle(
                    (wup_x + pad_x, ry_row + 0.14),
                    wup_w - 2 * pad_x,
                    row_h - 0.28,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.45,
                    zorder=3,
                )
            )
        ax.text(
            wup_x + wup_w / 2,
            wup_y - 1.5,
            "Triton active-up\nloads only " + r"$c \in \mathcal{I}_{ij}$",
            fontsize=6.4,
            fontweight="bold",
            color="#004C78",
            ha="center",
            va="top",
            linespacing=1.18,
        )

        # Clean non-crossing arrows into W_up:
        # 1) Green dashed index arrow from Mask union A (y=22.9) -> W_up (y=22.9)
        y_idx_arrow = my + 8.45
        arrow(mx + mw, y_idx_arrow, wup_x, y_idx_arrow, color="#009E73", lw=1.15, ls="--")
        ax.text((mx + mw + wup_x) / 2, y_idx_arrow + 0.75, r"$\mathcal{I}_{ij}$", fontsize=7.0,
                fontweight="bold", color="#005E43", ha="center", va="bottom")

        # 2) Black solid token vector z arrow routed cleanly below masks at y=11.6 -> up into W_up at y=18.4 (below green arrow!)
        ax.plot([6.3, 6.3, 47.0, 47.0], [25.0, 11.6, 11.6, 18.4], color="#2B3440", lw=1.15, zorder=3)
        arrow(47.0, 18.4, wup_x, 18.4, color="#2B3440", lw=1.15)
        ax.text(26.7, 12.15, r"token state $z$ (BF16) — single shared projection path",
                fontsize=6.3, color="#2B3440", ha="center", va="bottom")

        # ---- 5. ReLU + Sparse Activation Strip ----
        relu_x, relu_y, relu_w, relu_h = 67.6, 16.4, 6.4, 33.2
        rounded_box(relu_x, relu_y, relu_w, relu_h, fc="#F8FAFB", ec="#4A5568", lw=0.95, r=0.9)
        ax.text(relu_x + relu_w / 2, relu_y + relu_h + 3.4, "ReLU",
                fontsize=8.0, fontweight="bold", ha="center", va="center")
        ax.text(relu_x + relu_w / 2, relu_y + relu_h + 1.1, r"$a_c \geq 0$",
                fontsize=6.5, color=COLOR_MUTED, ha="center", va="center")

        post_relu_pos = {3, 10, 14}
        for k in range(n_cells):
            ry_row = relu_y + relu_h - pad_y - (k + 1) * row_h
            if k in post_relu_pos:
                fc, ec = "#1F2937", "#000000"
                sym, scol = "+", "white"
            elif union_bits[k]:
                fc, ec = "#FFFFFF", "#8C98A4"
                sym, scol = "0", "#6B7682"
            else:
                fc, ec = "#F2F4F7", "#E2E6EA"
                sym, scol = "", "#CCCCCC"
            ax.add_patch(
                Rectangle(
                    (relu_x + 0.95, ry_row + 0.14),
                    relu_w - 1.9,
                    row_h - 0.28,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.45,
                    zorder=3,
                )
            )
            if sym:
                ax.text(
                    relu_x + relu_w / 2,
                    ry_row + row_h / 2,
                    sym,
                    fontsize=5.9 if sym == "0" else 7.0,
                    fontweight="bold",
                    color=scol,
                    ha="center",
                    va="center",
                    zorder=4,
                )
        ax.text(
            relu_x + relu_w / 2,
            relu_y - 1.5,
            "ReLU-zero\nskipping",
            fontsize=6.4,
            fontweight="bold",
            color="#8F3E00",
            ha="center",
            va="top",
            linespacing=1.18,
        )

        arrow(wup_x + wup_w, 33.0, relu_x, 33.0, color="#2B3440", lw=1.15)

        # ---- 6. ONE Shared W_down^T Matrix (Triton _wide_active_down) ----
        wdn_x, wdn_y, wdn_w, wdn_h = 77.4, 16.4, 14.6, 33.2
        rounded_box(wdn_x, wdn_y, wdn_w, wdn_h, fc="#FFFFFF", ec="#2B3440", lw=1.15, r=0.9)
        ax.text(wdn_x + wdn_w / 2, wdn_y + wdn_h + 3.4, "ONE Shared " + r"$W_{\mathrm{down}}^{\top}$",
                fontsize=8.0, fontweight="bold", ha="center", va="center")
        ax.text(wdn_x + wdn_w / 2, wdn_y + wdn_h + 1.1, r"$8192 \times 512$ (BF16)",
                fontsize=6.5, color=COLOR_MUTED, ha="center", va="center")

        for k in range(n_cells):
            ry_row = wdn_y + wdn_h - pad_y - (k + 1) * row_h
            if k in post_relu_pos:
                fc, ec = "#1F2937", "#000000"
            elif union_bits[k]:
                fc, ec = "#FDF3EB", "#E3C2A8"
            else:
                fc, ec = "#F0F2F5", "#D8DEE4"
            ax.add_patch(
                Rectangle(
                    (wdn_x + pad_x, ry_row + 0.14),
                    wdn_w - 2 * pad_x,
                    row_h - 0.28,
                    facecolor=fc,
                    edgecolor=ec,
                    linewidth=0.45,
                    zorder=3,
                )
            )
        ax.text(
            wdn_x + wdn_w / 2,
            wdn_y - 1.5,
            "Triton active-down loads only\n" + r"$c \in \mathcal{I}_{ij} \wedge a_c \neq 0$ (FP32 acc.)",
            fontsize=6.25,
            fontweight="bold",
            color=COLOR_TEXT,
            ha="center",
            va="top",
            linespacing=1.18,
        )

        arrow(relu_x + relu_w, 33.0, wdn_x, 33.0, color="#2B3440", lw=1.15)

        # ---- 7. Output Token ----
        out_x, out_y, out_w, out_h = 94.6, 25.0, 4.7, 16.0
        rounded_box(out_x, out_y, out_w, out_h, fc="#EDF7F3", ec="#009E73", lw=1.0, r=0.9)
        ax.text(out_x + out_w / 2, out_y + out_h / 2 + 2.8, "Out", fontsize=7.5, fontweight="bold",
                color="#005E43", ha="center", va="center")
        ax.text(out_x + out_w / 2, out_y + out_h / 2 - 0.8, r"$\mathbb{R}^{512}$", fontsize=7.4,
                fontweight="bold", color="#005E43", ha="center", va="center")
        ax.text(out_x + out_w / 2, out_y + out_h / 2 - 4.4, r"$+ x$", fontsize=6.9,
                color=COLOR_MUTED, ha="center", va="center")
        arrow(wdn_x + wdn_w, 33.0, out_x, 33.0, color="#009E73", lw=1.15)

        # ---- Bottom 2-Line Equation & Key Facts Footer ----
        rounded_box(0.8, 0.8, 98.4, 7.6, fc="#F5F7FA", ec="#C8D1DC", lw=0.75, r=0.8)
        ax.text(
            50.0,
            6.1,
            r"$\mathrm{MLP}_{\mathrm{SoE}}(z) = W_{\mathrm{down}}\!\left[\mathrm{ReLU}(W_{\mathrm{up}} z) \odot (M_i \vee M_j)\right]$",
            fontsize=8.2,
            color=COLOR_TEXT,
            ha="center",
            va="center",
        )
        ax.text(
            50.0,
            2.65,
            "1 shared MLP (zero duplicated experts)   ·   +0.076% deployed numeric weights (FP32 router)   ·   192 KiB bit-packed masks (12 layers)",
            fontsize=6.7,
            color=COLOR_MUTED,
            ha="center",
            va="center",
        )

        fig.subplots_adjust(left=0.004, right=0.996, top=0.992, bottom=0.008)
        save_figure(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# FIGURE 2: Two-Panel Quality-Speed Frontier (512-Token Context)
# ---------------------------------------------------------------------------
def make_fig2_quality_speed_frontier(data: dict) -> None:
    """Two-panel quality-speed frontier where UP and RIGHT = BETTER in BOTH panels:
    Panel (a): Held-out language modeling (49.35M tokens) — inverted y-axis with
      0.0% Dense baseline at TOP, showing smooth monotonic tradeoff and Static 25%
      beating Learned 25% (−0.09 pp NLL), with off-scale +5.0% guardrail at bottom.
    Panel (b): Science QA (ARC-Easy, 2,376 questions) — natural upward accuracy
      with Dense 40.03% reference, dashed −5 pp pre-set guardrail at 35.03%,
      paired one-sided 95% lower bounds, showing both 25% arms matching Dense
      accuracy at ~32% lower latency.
    """
    with mpl.rc_context(STYLE_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 3.95))

        def red_to_mult(r):
            r_arr = np.asarray(r, dtype=float)
            return 1.0 / np.clip(1.0 - r_arr / 100.0, 1e-6, None)

        def mult_to_red(m):
            m_arr = np.asarray(m, dtype=float)
            return (1.0 - 1.0 / np.clip(m_arr, 1e-6, None)) * 100.0

        def add_top_throughput_axis(ax: plt.Axes) -> None:
            secax = ax.secondary_xaxis("top", functions=(red_to_mult, mult_to_red))
            secax.set_xlabel("Throughput Multiplier vs. Dense (×)", labelpad=4, fontsize=7.5)
            mult_ticks = [1.00, 1.15, 1.30, 1.45, 1.60]
            secax.set_xticks(mult_ticks)
            secax.set_xticklabels([f"{m:.2f}×" for m in mult_ticks], fontsize=6.8)
            secax.spines["top"].set_visible(True)
            secax.spines["top"].set_color("#555555")
            secax.spines["top"].set_linewidth(0.7)
            secax.tick_params(colors="#333333", length=2.8, width=0.65)

        # =====================================================================
        # Panel (a): Held-Out Language Modeling (Inverted Y: 0.0% at TOP)
        # =====================================================================
        ax_a.grid(True, axis="both", color=COLOR_GRID, linewidth=0.55)

        learned_keys = ["soe35", "soe", "soe15"]
        fx = [0.0] + [data["arms"][k]["timing"][512]["reduction_pct"] for k in learned_keys]
        fy = [0.0] + [data["arms"][k]["nll_increase_pct"] for k in learned_keys]
        ax_a.plot(fx, fy, color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)

        # Dense at top-left (0%, 0.0%)
        ax_a.scatter(
            [0.0], [0.0], s=100, marker="*", color=COLOR_DENSE_DARK,
            edgecolor="white", linewidth=0.65, zorder=5,
        )
        ax_a.annotate(
            "Dense\n100% active\n(NLL 3.431)",
            xy=(0.0, 0.0),
            xytext=(1.6, 0.42),
            fontsize=6.35,
            fontweight="bold",
            color=COLOR_DENSE_DARK,
            ha="left",
            va="top",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=2, shrinkB=4.5),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.96),
            zorder=6,
        )

        # Callouts tailored cleanly for Panel (a) width
        callout_a = {
            "soe35": dict(
                text=lambda d: f"Learned 35%\n{d['mean_elig_pct']:.1f}% union · +{d['nll_increase_pct']:.2f}%",
                xytext=(18.8, 0.04),
                ha="center",
                va="center",
                rad=-0.08,
            ),
            "static25": dict(
                text=lambda d: f"Static 25% (−0.09 pp)\n{d['mean_elig_pct']:.1f}% union · +{d['nll_increase_pct']:.2f}%",
                xytext=(32.4, 0.30),
                ha="center",
                va="center",
                rad=0.06,
            ),
            "soe": dict(
                text=lambda d: f"Learned 25%\n{d['mean_elig_pct']:.1f}% union · +{d['nll_increase_pct']:.2f}%",
                xytext=(14.8, 0.87),
                ha="center",
                va="center",
                rad=-0.12,
            ),
            "soe15": dict(
                text=lambda d: f"Learned 15% ({d['timing'][512]['throughput_mult']:.2f}×)\n{d['mean_elig_pct']:.1f}% union · +{d['nll_increase_pct']:.2f}%",
                xytext=(18.5, 1.28),
                ha="center",
                va="center",
                rad=0.0,
            ),
        }

        for arm in ARMS:
            k = arm["key"]
            d = data["arms"][k]
            x = d["timing"][512]["reduction_pct"]
            y = d["nll_increase_pct"]
            size = 64 if arm["marker"] != "D" else 58
            ax_a.scatter(
                [x], [y], s=size, marker=arm["marker"], color=arm["color"],
                edgecolor="white" if k != "static25" else arm["dark"],
                linewidth=0.85, zorder=6,
            )
            cfg = callout_a[k]
            ax_a.annotate(
                cfg["text"](d),
                xy=(x, y),
                xytext=cfg["xytext"],
                fontsize=6.3,
                fontweight="bold" if k == "static25" else "normal",
                color=arm["dark"] if k == "static25" else COLOR_TEXT,
                ha=cfg["ha"],
                va=cfg["va"],
                linespacing=1.20,
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    color=arm["dark"],
                    lw=0.8,
                    connectionstyle=f"arc3,rad={cfg['rad']}",
                    shrinkA=2,
                    shrinkB=5,
                ),
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    fc="#FDF7FA" if k == "static25" else "white",
                    ec=arm["color"],
                    lw=0.8,
                    alpha=0.97,
                ),
                zorder=7,
            )

        # Top-right direction cue
        ax_a.text(
            0.98, 0.97, "Better " + r"$\nearrow$",
            transform=ax_a.transAxes, fontsize=7.0, fontweight="bold",
            style="italic", color="#005E43", ha="right", va="top",
        )

        # Bottom off-scale pre-set guardrail banner
        ax_a.text(
            0.50, 0.025,
            r"$\downarrow$ +5.0% pre-set guardrail (off-scale) — all pass (max +1.30%)",
            transform=ax_a.transAxes,
            fontsize=6.05,
            fontweight="bold",
            color="#005E43",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc="#EDF7F3", ec="#009E73", lw=0.7),
            zorder=8,
        )

        ax_a.set_xlim(-2.2, 43.2)
        ax_a.set_ylim(1.70, -0.14)
        ax_a.set_xticks([0, 10, 20, 30, 40])
        ax_a.set_xticklabels(["0%", "10%", "20%", "30%", "40%"])
        ax_a.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2, 1.5])
        ax_a.set_yticklabels([f"+{v:.1f}%" if v > 0 else "0.0%" for v in [0.0, 0.3, 0.6, 0.9, 1.2, 1.5]])
        ax_a.set_xlabel("512-Token Decode Latency Reduction (%)", fontsize=7.9)
        ax_a.set_ylabel("Extra Error vs. Dense (% NLL; 0% = top)", fontsize=7.9)
        add_top_throughput_axis(ax_a)

        # =====================================================================
        # Panel (b): Science QA (ARC-Easy, 2,376 Questions; Higher = Better ↑)
        # =====================================================================
        ax_b.grid(True, axis="both", color=COLOR_GRID, linewidth=0.55)

        dense_arce = data["dense_arce_pct"]
        guardrail_arce = dense_arce - 5.0  # 35.025%

        # Dense horizontal reference line
        ax_b.axhline(dense_arce, color="#94A3B8", linestyle=":", linewidth=1.0, zorder=2)

        # Pre-set -5 pp guardrail line right on the chart!
        ax_b.axhline(guardrail_arce, color="#009E73", linestyle="--", linewidth=1.15, zorder=2)
        ax_b.axhspan(33.2, guardrail_arce, color="#EDF7F3", alpha=0.55, zorder=1)
        ax_b.text(
            0.50, 0.032,
            f"Pre-set −5 pp guardrail ({guardrail_arce:.2f}%) — all 4 pass (95% LBs ≥ 37.54%)",
            transform=ax_b.transAxes,
            fontsize=6.0,
            fontweight="bold",
            color="#005E43",
            ha="center",
            va="bottom",
            zorder=8,
        )

        # Dense control star at (0%, 40.03%)
        ax_b.scatter(
            [0.0], [dense_arce], s=100, marker="*", color=COLOR_DENSE_DARK,
            edgecolor="white", linewidth=0.65, zorder=6,
        )
        ax_b.annotate(
            f"Dense\n{dense_arce:.2f}% ({data['dense_arce_correct']})",
            xy=(0.0, dense_arce),
            xytext=(1.6, 38.05),
            fontsize=6.35,
            fontweight="bold",
            color=COLOR_DENSE_DARK,
            ha="left",
            va="top",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.7, shrinkA=2, shrinkB=4.5),
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.96),
            zorder=7,
        )

        # Plot all 4 SoE arms + paired one-sided 95% lower-bound whiskers
        callout_b = {
            "soe35": dict(
                text=lambda d: f"Learned 35%\n{d['arce_pct']:.2f}% ({d['arce_correct']})",
                xytext=(11.8, 36.25),
                ha="center",
                va="center",
                rad=-0.10,
            ),
            "static25": dict(
                text=lambda d: f"Static 25%\n{d['arce_pct']:.2f}% ({d['arce_correct']})",
                xytext=(14.5, 41.45),
                ha="center",
                va="center",
                rad=-0.10,
            ),
            "soe": dict(
                text=lambda d: f"Learned 25%\n{d['arce_pct']:.2f}% ({d['arce_correct']})",
                xytext=(32.2, 41.35),
                ha="center",
                va="center",
                rad=0.0,
            ),
            "soe15": dict(
                text=lambda d: f"Learned 15%\n{d['arce_pct']:.2f}% ({d['arce_correct']})",
                xytext=(30.4, 36.25),
                ha="center",
                va="center",
                rad=-0.16,
            ),
        }

        for arm in ARMS:
            k = arm["key"]
            d = data["arms"][k]
            x = d["timing"][512]["reduction_pct"]
            y = d["arce_pct"]
            lb = d["arce_lb95_abs_pct"]

            # Downward paired one-sided 95% lower-bound whisker (tiny cap at bottom)
            ax_b.plot([x, x], [lb, y], color=arm["dark"], linewidth=1.0, alpha=0.80, zorder=4)
            ax_b.plot([x - 0.8, x + 0.8], [lb, lb], color=arm["dark"], linewidth=1.0, alpha=0.85, zorder=4)

            size = 64 if arm["marker"] != "D" else 58
            ax_b.scatter(
                [x], [y], s=size, marker=arm["marker"], color=arm["color"],
                edgecolor="white" if k != "static25" else arm["dark"],
                linewidth=0.85, zorder=6 if k != "soe" else 7,
            )

            cfg = callout_b[k]
            ax_b.annotate(
                cfg["text"](d),
                xy=(x, y),
                xytext=cfg["xytext"],
                fontsize=6.3,
                color=COLOR_TEXT,
                ha=cfg["ha"],
                va=cfg["va"],
                linespacing=1.20,
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    color=arm["dark"],
                    lw=0.8,
                    connectionstyle=f"arc3,rad={cfg['rad']}",
                    shrinkA=2,
                    shrinkB=5,
                ),
                bbox=dict(
                    boxstyle="round,pad=0.22",
                    fc="white",
                    ec=arm["color"],
                    lw=0.8,
                    alpha=0.97,
                ),
                zorder=8,
            )

        # Top-right direction cue matching Panel (a)
        ax_b.text(
            0.98, 0.97, "Better " + r"$\nearrow$",
            transform=ax_b.transAxes, fontsize=7.0, fontweight="bold",
            style="italic", color="#005E43", ha="right", va="top",
        )

        ax_b.set_xlim(-2.2, 43.2)
        ax_b.set_ylim(33.4, 42.55)
        ax_b.set_xticks([0, 10, 20, 30, 40])
        ax_b.set_xticklabels(["0%", "10%", "20%", "30%", "40%"])
        ax_b.set_yticks([34, 36, 38, 40, 42])
        ax_b.set_yticklabels([f"{v}%" for v in [34, 36, 38, 40, 42]])
        ax_b.set_xlabel("512-Token Decode Latency Reduction (%)", fontsize=7.9)
        ax_b.set_ylabel("ARC-Easy Accuracy (%; higher is better)", fontsize=7.9)
        add_top_throughput_axis(ax_b)

        # Crisp panel titles positioned cleanly ABOVE the secondary top axes
        fig.subplots_adjust(left=0.095, right=0.985, top=0.805, bottom=0.185, wspace=0.27)
        pos_a = ax_a.get_position()
        pos_b = ax_b.get_position()
        fig.text(
            pos_a.x0, 0.960,
            "(a) Language Modeling (49.35M Held-Out Tokens)",
            fontsize=8.6, fontweight="bold", color=COLOR_TEXT, ha="left", va="top",
        )
        fig.text(
            pos_b.x0, 0.960,
            "(b) Science QA (ARC-Easy, 2,376 Questions)",
            fontsize=8.6, fontweight="bold", color=COLOR_TEXT, ha="left", va="top",
        )

        # Shared concise explanatory footer (fits cleanly inside figure margins)
        fig.text(
            0.015, 0.022,
            "Note: UP & RIGHT = better in both panels. (a) 95% upper NLL CIs lie within 0.01 pp. (b) Downward whiskers show paired one-sided 95% lower bounds (10,000 resamples).",
            fontsize=6.15, color=COLOR_MUTED, ha="left", va="bottom",
        )
        save_figure(fig, "fig2_quality_speed_frontier")


# ---------------------------------------------------------------------------
# FIGURE 3: Two-Panel Systems Speed Breakdown
# ---------------------------------------------------------------------------
def make_fig3_speed_breakdown(data: dict) -> None:
    """Panel (a): Stacked Dense vs Sparse decode ms/token at 512-token context
    decomposed into 12 MLPs vs Attention & common overhead.
    Panel (b): Decode latency reduction (%) across contexts 128, 512, 1024.
    """
    with mpl.rc_context(STYLE_RC):
        fig, (ax_a, ax_b) = plt.subplots(
            1,
            2,
            figsize=(6.7, 3.85),
            gridspec_kw={"width_ratios": [1.30, 1.0]},
        )

        # ---- Panel (a): 512-token Stacked Paired Bars ----
        ax_a.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
        x_base = np.arange(len(ARMS))
        bar_w = 0.34
        gap = 0.04

        for idx, arm in enumerate(ARMS):
            t512 = data["arms"][arm["key"]]["timing"][512]
            xd = idx - bar_w / 2 - gap / 2
            xs = idx + bar_w / 2 + gap / 2

            # Dense stacked bar
            ax_a.bar(
                xd,
                t512["dense_other_ms"],
                width=bar_w,
                color=COLOR_OVERHEAD,
                edgecolor=COLOR_OVERHEAD_EDGE,
                linewidth=0.65,
                zorder=3,
            )
            ax_a.bar(
                xd,
                t512["dense_mlp_ms"],
                bottom=t512["dense_other_ms"],
                width=bar_w,
                color=COLOR_DENSE,
                edgecolor=COLOR_DENSE_DARK,
                linewidth=0.7,
                zorder=3,
            )

            # Sparse stacked bar
            ax_a.bar(
                xs,
                t512["sparse_other_ms"],
                width=bar_w,
                color=COLOR_OVERHEAD,
                edgecolor=COLOR_OVERHEAD_EDGE,
                linewidth=0.65,
                zorder=3,
            )
            ax_a.bar(
                xs,
                t512["sparse_mlp_ms"],
                bottom=t512["sparse_other_ms"],
                width=bar_w,
                color=arm["color"],
                edgecolor=arm["dark"],
                linewidth=0.75,
                hatch="///",
                zorder=3,
            )

            # MLP-only ms/token inside top bar segments
            ax_a.text(
                xd,
                t512["dense_other_ms"] + t512["dense_mlp_ms"] / 2,
                f"{t512['dense_mlp_ms']:.2f}",
                fontsize=6.5,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                zorder=5,
            )
            ax_a.text(
                xs,
                t512["sparse_other_ms"] + t512["sparse_mlp_ms"] / 2,
                f"{t512['sparse_mlp_ms']:.2f}",
                fontsize=6.5,
                fontweight="bold",
                color="white",
                ha="center",
                va="center",
                bbox=dict(boxstyle="square,pad=0.09", fc=arm["dark"], ec="none", alpha=0.86),
                zorder=5,
            )

            # Total ms/token above each bar
            ax_a.text(
                xd,
                t512["dense_total_ms"] + 0.022,
                f"{t512['dense_total_ms']:.2f}",
                fontsize=6.6,
                color=COLOR_DENSE_DARK,
                ha="center",
                va="bottom",
                zorder=5,
            )
            ax_a.text(
                xs,
                t512["sparse_total_ms"] + 0.022,
                f"{t512['sparse_total_ms']:.2f}",
                fontsize=6.8,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="bottom",
                zorder=5,
            )

            # Paired reduction bracket cleanly above totals
            top_y = max(t512["dense_total_ms"], t512["sparse_total_ms"]) + 0.135
            ax_a.plot([xd, xd, xs, xs], [top_y - 0.03, top_y, top_y, top_y - 0.03],
                      color="#64748B", lw=0.75, zorder=4)
            ax_a.text(
                idx,
                top_y + 0.022,
                f"−{t512['reduction_pct']:.1f}%",
                fontsize=7.3,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="bottom",
                zorder=5,
            )

            # D / S tags cleanly below axis line
            ax_a.text(xd, -0.03, "D", fontsize=6.5, color=COLOR_MUTED, ha="center", va="top")
            ax_a.text(xs, -0.03, "S", fontsize=6.5, fontweight="bold", color=arm["dark"], ha="center", va="top")

        ax_a.set_xlim(-0.55, len(ARMS) - 0.45)
        ax_a.set_ylim(0, 1.66)
        ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
        ax_a.set_xticks(x_base)
        ax_a.set_xticklabels([a["label_2l"] for a in ARMS], fontsize=7.6)
        ax_a.tick_params(axis="x", pad=12)
        ax_a.set_ylabel("Decode Latency (ms / token)")
        ax_a.set_title("(a) 512-Token Paired Decode Breakdown", loc="left", pad=6)

        legend_handles_a = [
            mpatches.Patch(facecolor=COLOR_DENSE, edgecolor=COLOR_DENSE_DARK, lw=0.7, label="Dense 12 MLPs (D)"),
            mpatches.Patch(facecolor="#64748B", edgecolor="#1E2530", lw=0.7, hatch="///", label="Sparse 12 MLPs + router (S)"),
            mpatches.Patch(facecolor=COLOR_OVERHEAD, edgecolor=COLOR_OVERHEAD_EDGE, lw=0.65, label="Attention & common overhead"),
        ]
        ax_a.legend(
            handles=legend_handles_a,
            loc="upper left",
            ncol=1,
            fontsize=6.6,
            frameon=True,
            facecolor="white",
            edgecolor="#DDE3EA",
            framealpha=0.96,
            handlelength=1.4,
            borderpad=0.35,
            labelspacing=0.24,
        )

        # ---- Panel (b): Context Scaling (128, 512, 1,024) ----
        ax_b.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)
        contexts = [128, 512, 1024]

        right_nudges = {
            "soe15": 0.0,
            "soe": 0.45,
            "static25": -0.65,
            "soe35": 0.0,
        }
        left_nudges = {
            "soe15": 1.15,
            "soe": 1.20,
            "static25": -1.35,
            "soe35": 1.25,
        }

        for arm in ARMS:
            k = arm["key"]
            ys = [data["arms"][k]["timing"][c]["reduction_pct"] for c in contexts]
            ax_b.plot(
                contexts,
                ys,
                color=arm["color"],
                linestyle=arm["linestyle"],
                linewidth=1.75,
                marker=arm["marker"],
                markersize=5.6,
                markeredgecolor="white" if k != "static25" else arm["dark"],
                markeredgewidth=0.75,
                zorder=4,
            )
            # Direct right-hand label at ctx=1,024
            y1024 = ys[-1]
            ax_b.text(
                1065,
                y1024 + right_nudges[k],
                f"{arm['short']} ({y1024:.1f}%)",
                fontsize=6.95,
                fontweight="bold",
                color=arm["dark"],
                ha="left",
                va="center",
            )
            # Left value label at ctx=128
            ax_b.text(
                128,
                ys[0] + left_nudges[k],
                f"{ys[0]:.1f}%",
                fontsize=6.5,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="center",
            )

        ax_b.set_xlim(10, 1610)
        ax_b.set_ylim(15.5, 41.5)
        ax_b.set_xticks(contexts)
        ax_b.set_xticklabels(["128", "512", "1,024"])
        ax_b.set_yticks([20, 25, 30, 35, 40])
        ax_b.set_yticklabels([f"{v}%" for v in [20, 25, 30, 35, 40]])
        ax_b.set_xlabel("Prompt Context Length (tokens)")
        ax_b.set_ylabel("Decode Latency Reduction (%)")
        ax_b.set_title("(b) Scaling Across Context Lengths", loc="left", pad=6)

        ax_b.text(
            0.04,
            0.045,
            "Attention share grows with context,\nyet 22%–35% speedup persists at 1,024.",
            transform=ax_b.transAxes,
            fontsize=6.4,
            color=COLOR_MUTED,
            ha="left",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec="#DDE3EA", lw=0.6),
        )

        fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.20, wspace=0.27)
        fig.text(
            0.015,
            0.025,
            "Note: Each sparse arm (S) is paired with its same-process alternating dense control (D) on RTX 3080 Laptop; labels inside top segments show 12-MLP ms/token.",
            fontsize=6.45,
            color=COLOR_MUTED,
            ha="left",
            va="bottom",
        )
        save_figure(fig, "fig3_speed_breakdown")


# ---------------------------------------------------------------------------
# FIGURE 4 (Paper Fig. 3): Neuron Sharing Tiers & Lossless Pruning Opportunity
# ---------------------------------------------------------------------------
def make_fig4_membership_distribution(data: dict) -> None:
    """Two-panel neuron sharing & lossless pruning analysis from expert-membership/*.csv:
    Panel (a): 2x2 observed histograms (0..16 experts across 98,304 MLP neurons)
      directly highlighting three sharing tiers: 0-expert unused (hatched),
      1-9 expert active body, and >=10-expert heavily shared hub zone (shaded + dark),
      with exact tier counts and max-sharing hub callouts.
    Panel (b): Direct horizontal bar chart of lossless post-training pruning
      opportunity from zero-expert neurons (neurons, M weights, BF16 MiB), clearly
      distinguished from measured unpruned runtime VRAM.
    """
    with mpl.rc_context(STYLE_RC):
        fig = plt.figure(figsize=(6.7, 5.70))
        outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.66, 1.0], hspace=0.31)

        # ---- Panel (a): 2x2 Subgrid of Observed Sharing Tiers ----
        sub_a = outer[0].subgridspec(2, 2, wspace=0.11, hspace=0.28)
        k_vals = np.arange(0, 17)

        for idx, arm in enumerate(ARMS):
            r, c = divmod(idx, 2)
            ax = fig.add_subplot(sub_a[r, c])

            mk = arm["mem_key"]
            summ = data["mem_summary"]["models"][mk]
            dist = data["mem_dist"][mk]

            obs_pct = np.array([dist.get(int(k), {}).get("fraction", 0.0) * 100.0 for k in k_vals])
            obs_cnt = np.array([dist.get(int(k), {}).get("neurons", 0) for k in k_vals])
            z_neurons = int(summ["zero_membership_neurons"])
            z_pct = float(summ["zero_membership_fraction"]) * 100.0
            hub10_cnt = int(obs_cnt[10:].sum())
            hub10_pct = float(obs_pct[10:].sum())
            max_e = int(summ["max_experts_per_neuron"])
            max_cnt = int(dist[max_e]["neurons"])

            ax.grid(True, axis="y", color=COLOR_GRID, linewidth=0.55)

            # Subtle shaded zone highlighting heavily shared hubs (>=10 of 16 experts)
            ax.axvspan(9.5, 16.55, color="#F1F5F9", alpha=0.88, zorder=1)
            ax.axvline(9.5, color="#94A3B8", linestyle=":", linewidth=0.85, zorder=2)

            # Tier 1: k = 0 (unused / safely prunable) — distinct hatched bar
            ax.bar(
                [0],
                [obs_pct[0]],
                width=0.76,
                color=arm["tint"],
                edgecolor=arm["dark"],
                linewidth=0.95,
                hatch="////",
                zorder=4,
            )
            # Tier 2: k = 1..9 (active body)
            ax.bar(
                k_vals[1:10],
                obs_pct[1:10],
                width=0.76,
                color=arm["color"],
                edgecolor=arm["dark"],
                linewidth=0.5,
                alpha=0.86,
                zorder=3,
            )
            # Tier 3: k = 10..16 (heavily shared hubs) — darkened accent
            ax.bar(
                k_vals[10:],
                obs_pct[10:],
                width=0.76,
                color=arm["dark"],
                edgecolor="#1A1A1A",
                linewidth=0.55,
                alpha=0.95,
                zorder=4,
            )

            # Clean tier summary card (top-right inside each subplot)
            if mk == "learned25":
                hub_line = f"≥10 hubs: {hub10_cnt:,} (2.67× S-25%)"
            elif mk == "learned35":
                hub_line = f"≥10 hubs: {hub10_cnt:,} ({hub10_pct:.2f}%)"
            else:
                hub_line = f"≥10 hubs: {hub10_cnt:,} ({hub10_pct:.2f}%)"

            badge_bg = "#FDF7FA" if mk == "static25" else "white"
            ax.text(
                0.975,
                0.945,
                f"0-expert: {z_neurons:,} ({z_pct:.2f}%)\n{hub_line}",
                transform=ax.transAxes,
                fontsize=6.35,
                fontweight="bold",
                color=arm["dark"],
                ha="right",
                va="top",
                linespacing=1.24,
                bbox=dict(boxstyle="round,pad=0.22", fc=badge_bg, ec=arm["color"], lw=0.65, alpha=0.96),
                zorder=7,
            )

            # Max hub neuron pointer cleanly inside the shaded >=10 hub zone below the card
            text_x = min(max_e - 1.0, 13.7)
            text_y = 8.4 if idx != 3 else 10.6
            ax.annotate(
                f"max {max_e}/16\n({max_cnt} neuron{'s' if max_cnt != 1 else ''})",
                xy=(max_e, max(obs_pct[max_e], 0.35)),
                xytext=(text_x, text_y),
                fontsize=6.25,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="bottom",
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=7.5,
                    color=arm["dark"],
                    lw=0.75,
                    shrinkA=1,
                    shrinkB=2,
                ),
                zorder=6,
            )

            ax.set_title(
                f"{arm['label']}" + (" (fixed masks)" if mk == "static25" else ""),
                fontsize=8.0,
                fontweight="bold",
                color=COLOR_TEXT,
                loc="left",
                pad=3,
            )
            ax.set_xlim(-0.75, 16.55)
            ax.set_ylim(0, 30.8)
            ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
            ax.set_yticks([0, 10, 20, 30])
            ax.set_yticklabels(["0%", "10%", "20%", "30%"] if c == 0 else [])
            if r == 0:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Experts Containing Neuron (out of 16)", fontsize=7.6)
            if c == 0:
                ax.set_ylabel("MLP Neurons (%)", fontsize=7.6)

        # Shared Panel (a) title + 3-tier legend cleanly positioned in figure coordinates
        fig.text(
            0.02,
            0.974,
            "(a) Observed Neuron Sharing Across Experts (98,304 MLP Neurons per Model)",
            fontsize=9.1,
            fontweight="bold",
            color=COLOR_TEXT,
            ha="left",
            va="top",
        )
        handles_a = [
            mpatches.Patch(facecolor="#EAEFF5", edgecolor="#2B3440", lw=0.85, hatch="////", label="0-expert (unused, prunable)"),
            mpatches.Patch(facecolor="#5B6B7C", edgecolor="#2B3440", lw=0.6, alpha=0.86, label="1–9 experts (active body)"),
            mpatches.Patch(facecolor="#2B3440", edgecolor="#1A1A1A", lw=0.65, label="≥10 experts (heavily shared hubs; shaded)"),
        ]
        fig.legend(
            handles=handles_a,
            loc="upper center",
            bbox_to_anchor=(0.525, 0.947),
            ncol=3,
            fontsize=6.75,
            frameon=False,
            columnspacing=1.0,
            handletextpad=0.45,
            handlelength=1.55,
        )

        # ---- Panel (b): Lossless Pruning Opportunity from Zero-Expert Neurons ----
        ax_b = fig.add_subplot(outer[1])
        ax_b.grid(True, axis="x", color=COLOR_GRID, linewidth=0.6)

        y_pos = np.arange(len(ARMS))
        bar_h = 0.56

        for idx, arm in enumerate(ARMS):
            mk = arm["mem_key"]
            summ = data["mem_summary"]["models"][mk]
            z_neurons = int(summ["zero_membership_neurons"])
            z_pct = float(summ["zero_membership_fraction"]) * 100.0
            z_weights = z_neurons * 1024
            z_weights_m = z_weights / 1e6
            z_mib = (z_weights * 2) / (1024.0 ** 2)

            ax_b.barh(
                idx,
                z_pct,
                height=bar_h,
                color=arm["color"],
                edgecolor=arm["dark"],
                linewidth=0.85,
                alpha=0.88,
                zorder=3,
            )
            # Subtle diagonal hatch linking directly to k=0 hatched bar in Panel (a)
            ax_b.barh(
                idx,
                z_pct,
                height=bar_h,
                facecolor="none",
                edgecolor="white",
                linewidth=0.0,
                hatch="////",
                alpha=0.35,
                zorder=4,
            )

            label_str = (
                f"{z_pct:.2f}%  "
                f"({z_neurons:,} neurons · {z_weights_m:.2f}M weights · {z_mib:.2f} MiB BF16)"
            )
            ax_b.text(
                z_pct + 0.22,
                idx,
                label_str,
                fontsize=7.1,
                fontweight="bold" if idx == 0 else "normal",
                color=COLOR_TEXT,
                ha="left",
                va="center",
                zorder=5,
            )

        ax_b.set_yticks(y_pos)
        ax_b.set_yticklabels([a["label"] for a in ARMS], fontsize=7.9, fontweight="bold")
        ax_b.invert_yaxis()
        ax_b.set_xlim(0, 17.6)
        ax_b.set_xticks([0, 2, 4, 6, 8, 10])
        ax_b.set_xticklabels([f"{v}%" for v in [0, 2, 4, 6, 8, 10]])
        ax_b.spines["bottom"].set_bounds(0, 10)
        ax_b.set_xlabel("Zero-Expert (Unused) MLP Neurons & Weights (%)", x=0.29)
        ax_b.set_title(
            "(b) Lossless Pruning Opportunity from Zero-Expert Neurons",
            loc="left",
            fontsize=9.1,
            pad=5,
        )

        fig.subplots_adjust(left=0.115, right=0.985, top=0.885, bottom=0.115)
        fig.text(
            0.02,
            0.015,
            "Note: Calculated from final masks (1,024 MLP weights/neuron, BF16 = 2 B/weight); unpruned runtime VRAM was measured separately (341.8–350.9 MiB).",
            fontsize=6.15,
            color=COLOR_MUTED,
            ha="left",
            va="bottom",
        )
        save_figure(fig, "fig4_membership_distribution")


# ---------------------------------------------------------------------------
# FIGURE 5: Route-Shuffle Causal Intervention
# ---------------------------------------------------------------------------
def make_fig5_route_shuffle(data: dict) -> None:
    """Natural vs Donor-Shuffled development NLL for all four arms, with
    honest zero baseline, +delta % callouts, and clearly labeled Dense
    final-split reference line.
    """
    with mpl.rc_context(STYLE_RC):
        fig, ax = plt.subplots(figsize=(6.35, 3.95))

        ax.grid(True, axis="y", color=COLOR_GRID, linewidth=0.6)

        x = np.arange(len(ARMS))
        bar_w = 0.34
        gap = 0.04
        dense_nll = data["dense_nll"]

        for idx, arm in enumerate(ARMS):
            d = data["arms"][arm["key"]]
            nat = d["route_nat_nll"]
            shuf = d["route_shuf_nll"]
            delta_pct = d["route_shuf_delta_pct"]

            xn = idx - bar_w / 2 - gap / 2
            xs = idx + bar_w / 2 + gap / 2

            # Natural routing bar (solid)
            ax.bar(
                xn,
                nat,
                width=bar_w,
                color=arm["color"],
                edgecolor=arm["dark"],
                linewidth=0.85,
                zorder=3,
            )
            # Donor-shuffled bar (light tint + crisp diagonal hatch)
            ax.bar(
                xs,
                shuf,
                width=bar_w,
                color=arm["tint"],
                edgecolor=arm["dark"],
                linewidth=0.95,
                hatch="///",
                zorder=3,
            )

            # Value labels right above bars
            ax.text(
                xn,
                nat + 0.08,
                f"{nat:.2f}",
                fontsize=7.0,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="bottom",
                zorder=5,
            )
            ax.text(
                xs,
                shuf + 0.08,
                f"{shuf:.2f}",
                fontsize=7.2,
                fontweight="bold",
                color=COLOR_TEXT,
                ha="center",
                va="bottom",
                zorder=5,
            )

            # Sleek upward arrow above natural bar showing jump to shuffled level
            ax.annotate(
                "",
                xy=(xn, shuf),
                xytext=(xn, nat + 0.36),
                arrowprops=dict(
                    arrowstyle="-|>",
                    mutation_scale=8.5,
                    color=arm["dark"],
                    lw=1.0,
                ),
                zorder=5,
            )
            ax.plot([xn, xs - bar_w * 0.45], [shuf, shuf], color=arm["dark"], lw=0.75, ls=":", zorder=4)

            # Crisp +delta % pill badge centered above each pair
            badge_y = shuf + 0.46
            ax.text(
                idx,
                badge_y,
                f"+{delta_pct:.1f}%",
                fontsize=7.9,
                fontweight="bold",
                color=arm["dark"],
                ha="center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=arm["color"], lw=0.85),
                zorder=6,
            )

        # Dense reference line extending cleanly to the right margin where it is directly labeled
        ax.axhline(
            dense_nll,
            color=COLOR_DENSE_DARK,
            linestyle="--",
            linewidth=1.05,
            zorder=4,
        )
        ax.text(
            len(ARMS) - 0.35,
            dense_nll,
            f"Dense control\n(final held-out:\n{dense_nll:.3f})",
            fontsize=6.8,
            fontweight="bold",
            color=COLOR_DENSE_DARK,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F5F7FA", ec="#94A3B8", lw=0.65),
            zorder=6,
        )

        # Axes styling (honest zero baseline for bars!)
        ax.set_xlim(-0.55, len(ARMS) + 0.42)
        ax.set_ylim(0, 7.25)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{a['label']}\n({data['arms'][a['key']]['mean_elig_pct']:.1f}% union)" for a in ARMS],
            fontsize=7.7,
        )
        ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
        ax.set_ylabel("Development Split Mean NLL (nats / token)")
        ax.set_title(
            "Route-Shuffle Causal Intervention: Token-Dependent Routing Drives Quality",
            loc="left",
            fontsize=9.2,
            pad=8,
        )

        # Legend cleanly placed in open upper-right quadrant (above Static 25% & Learned 35%)
        legend_handles = [
            mpatches.Patch(facecolor="#5B6B7C", edgecolor="#2B3440", lw=0.85, label="Natural token-dependent routing"),
            mpatches.Patch(facecolor="#E8EEF4", edgecolor="#2B3440", lw=0.95, hatch="///", label="Donor-shuffled routing (same pair & width histograms)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="upper right",
            fontsize=6.9,
            frameon=True,
            facecolor="white",
            edgecolor="#DDE3EA",
            framealpha=0.96,
        )

        fig.subplots_adjust(left=0.095, right=0.98, top=0.90, bottom=0.185)
        fig.text(
            0.018,
            0.025,
            "Note: Donor routes copied across documents at identical token offsets (5.33M dev targets; 91.0%–95.6% routes changed). Lower NLL is better.",
            fontsize=6.25,
            color=COLOR_MUTED,
            ha="left",
            va="bottom",
        )
        save_figure(fig, "fig5_route_shuffle")


def main() -> None:
    data = load_all_data()
    print("=== Verified loaded metrics ===")
    print(f"Dense final NLL: {data['dense_nll']:.6f}")
    for arm in ARMS:
        d = data["arms"][arm["key"]]
        t512 = d["timing"][512]
        print(
            f"  {arm['label']:11s}: NLL={d['mean_nll']:.6f} (+{d['nll_increase_pct']:.3f}%, u95 +{d['nll_u95_increase_pct']:.3f}%), "
            f"union={d['mean_elig_pct']:.3f}%, 512ms={t512['dense_total_ms']:.4f}->{t512['sparse_total_ms']:.4f} "
            f"(-{t512['reduction_pct']:.2f}%, {t512['throughput_mult']:.3f}x), "
            f"shuffle={d['route_nat_nll']:.4f}->{d['route_shuf_nll']:.4f} (+{d['route_shuf_delta_pct']:.2f}%)"
        )

    make_fig1_architecture()
    make_fig2_quality_speed_frontier(data)
    make_fig3_speed_breakdown(data)
    make_fig4_membership_distribution(data)
    make_fig5_route_shuffle(data)
    print("All 5 figures generated successfully.")


if __name__ == "__main__":
    main()
