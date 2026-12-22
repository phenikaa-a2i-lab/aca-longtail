"""Generate a 300-DPI publication-ready Graphical Abstract (PNG, PDF, TIFF) for CMC.

All plotted bars and curves are loaded strictly from `experiments_real/results/summary_tables.json`
(297 real MedMNIST+ runs) with zero fabricated values.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "results" / "summary_tables.json"
OUT_DIR = REPO_ROOT / "figures"

# Cohesive publication palette
NAVY = "#1B365D"
RED = "#C83E2B"
RED_LIGHT = "#FDF0EE"
TEAL = "#008060"
TEAL_LIGHT = "#EDF8F5"
BLUE = "#2B5B84"
BLUE_LIGHT = "#EEF4FA"
AMBER = "#D97706"
AMBER_LIGHT = "#FFF8EB"
PURPLE = "#A84A84"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#475569"
BORDER_GRAY = "#CBD5E1"


def draw_card(ax: plt.Axes, x: float, y: float, w: float, h: float, *,
              fc: str = "white", ec: str = BORDER_GRAY, lw: float = 1.4, rad: float = 0.015, z: int = 1) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes, zorder=z,
    )
    ax.add_patch(box)


def draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = NAVY, lw: float = 2.0) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=color, linewidth=lw, transform=ax.transAxes, zorder=6,
    )
    ax.add_patch(arr)


def main() -> None:
    import argparse
    global OUT_DIR
    p = argparse.ArgumentParser(description="Generate 300-DPI Graphical Abstract (PNG/PDF/TIFF).")
    p.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    OUT_DIR = args.out_dir
    with open(args.summary, encoding="utf-8") as f:
        cells = json.load(f)["cells"]

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Clean 16:8.2 widescreen aspect ratio (ideal for journal graphical abstracts)
    fig = plt.figure(figsize=(14.0, 7.1), facecolor="white")
    bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    # =====================================================================
    # TOP TITLE BANNER
    # =====================================================================
    draw_card(bg, 0.015, 0.875, 0.97, 0.105, fc=NAVY, ec=NAVY, lw=0, rad=0.014, z=2)
    bg.text(
        0.50, 0.946,
        "Why Class-Dependent Noise Augmentation Breaks Rare-Disease Detection",
        ha="center", va="center", fontsize=15.0, fontweight="bold", color="white", zorder=3,
    )
    bg.text(
        0.50, 0.902,
        "Double-Control Causal Attribution Across 297 Real MedMNIST+ Runs  ·  Dermoscopy, Chest X-Ray & Breast Ultrasound (28×28 & 224×224)",
        ha="center", va="center", fontsize=9.8, color="#DCE8F5", zorder=3,
    )

    # =====================================================================
    # THREE MAIN STAGE CARDS
    # =====================================================================
    # Card 1: Problem & Mechanism
    draw_card(bg, 0.015, 0.03, 0.295, 0.82, fc="#FAFAFC", ec=RED, lw=1.6, rad=0.014, z=1)
    draw_card(bg, 0.015, 0.795, 0.295, 0.055, fc=RED, ec=RED, lw=0, rad=0.010, z=2)
    bg.text(0.1625, 0.822, "1. THE NOISE-SHORTCUT FAILURE", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=3)

    # Card 2: Double-Control Proof & Probe
    draw_card(bg, 0.335, 0.03, 0.340, 0.82, fc="#FAFAFC", ec=BLUE, lw=1.6, rad=0.014, z=1)
    draw_card(bg, 0.335, 0.795, 0.340, 0.055, fc=BLUE, ec=BLUE, lw=0, rad=0.010, z=2)
    bg.text(0.505, 0.822, "2. DOUBLE-CONTROL PROOF & PROBE", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=3)

    # Card 3: Hidden Post-Annealing Trap & Safeguards
    draw_card(bg, 0.700, 0.03, 0.285, 0.82, fc="#FAFAFC", ec=TEAL, lw=1.6, rad=0.014, z=1)
    draw_card(bg, 0.700, 0.795, 0.285, 0.055, fc=TEAL, ec=TEAL, lw=0, rad=0.010, z=2)
    bg.text(0.8425, 0.822, "3. DORMANT TRAP & SAFEGUARDS", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="white", zorder=3)

    # Connectors between main cards
    draw_arrow(bg, 0.312, 0.44, 0.334, 0.44, color=NAVY, lw=2.4)
    draw_arrow(bg, 0.677, 0.44, 0.699, 0.44, color=NAVY, lw=2.4)

    # =====================================================================
    # CONTENT — COLUMN 1: MECHANISM & CLINICAL ROUTING HAZARD
    # =====================================================================
    # Sub-box 1a: Imbalanced training with ACA
    draw_card(bg, 0.030, 0.615, 0.265, 0.160, fc="white", ec=BORDER_GRAY, lw=1.1, rad=0.010, z=2)
    bg.text(0.1625, 0.752, "Class-Indexed ACA Training", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=NAVY, zorder=3)
    bg.text(0.044, 0.706, "• Common classes (Head): low noise", ha="left", va="center",
            fontsize=8.6, color=TEXT_DARK, zorder=3)
    bg.text(0.282, 0.706, r"$\sigma_{\mathrm{head}} = 0.013$", ha="right", va="center",
            fontsize=8.6, fontweight="bold", color=BLUE, zorder=3)
    bg.text(0.044, 0.668, "• Rare diseases (Tail): high noise", ha="left", va="center",
            fontsize=8.6, color=TEXT_DARK, zorder=3)
    bg.text(0.282, 0.668, r"$\sigma_{\mathrm{tail}} = 0.043$", ha="right", va="center",
            fontsize=8.6, fontweight="bold", color=RED, zorder=3)
    bg.text(0.1625, 0.634, "Mutual Information:  " + r"$I(Y; \sigma) = $" + "0.57–1.53 nats",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=RED, zorder=3)

    draw_arrow(bg, 0.1625, 0.613, 0.1625, 0.578, color=RED, lw=2.0)

    # Sub-box 1b: Theoretical shortcut concentration
    draw_card(bg, 0.030, 0.415, 0.265, 0.160, fc=RED_LIGHT, ec=RED, lw=1.1, rad=0.010, z=2)
    bg.text(0.1625, 0.552, "Pixel-Variance Shortcut (Prop. 1)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=RED, zorder=3)
    bg.text(0.1625, 0.506, r"$P_{\mathrm{err}} \leq \exp(-c_0\, M\, \Delta\sigma^2 / \sigma_{\mathrm{tail}}^4)$",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=TEXT_DARK, zorder=3)
    bg.text(0.1625, 0.460, "224×224 gives 64× more pixels (M = 50,176),\nmaking the noise detector sharper than 28×28.\nBalanced Softmax O(1) shift cannot stop Θ(M) cue!",
            ha="center", va="center", fontsize=7.9, color=TEXT_DARK, linespacing=1.28, zorder=3)

    draw_arrow(bg, 0.1625, 0.413, 0.1625, 0.378, color=RED, lw=2.0)

    # Sub-box 1c: Clean-test clinical collapse
    draw_card(bg, 0.030, 0.055, 0.265, 0.320, fc="white", ec=RED, lw=1.3, rad=0.010, z=2)
    bg.text(0.1625, 0.350, "Clean-Test Clinical Collapse (σ = 0)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=RED, zorder=3)
    bg.text(0.1625, 0.304, "99.7%", ha="center", va="center",
            fontsize=22.0, fontweight="bold", color=RED, zorder=3)
    bg.text(0.1625, 0.256, "of 2,005 DermaMNIST-224 test scans\nrouted into benign nevi (lowest-noise class)",
            ha="center", va="center", fontsize=8.3, color=TEXT_DARK, linespacing=1.22, zorder=3)

    # Crisp divider & verified clinical stats
    bg.plot([0.048, 0.277], [0.218, 0.218], color=BORDER_GRAY, lw=1.0, transform=bg.transAxes, zorder=3)
    bg.text(0.046, 0.188, "• Melanoma missed:", ha="left", va="center", fontsize=8.5, color=TEXT_DARK, zorder=3)
    bg.text(0.280, 0.188, "99.3% (0.007 recall)", ha="right", va="center", fontsize=8.5, fontweight="bold", color=RED, zorder=3)
    bg.text(0.046, 0.150, "• Basal Cell Carcinoma:", ha="left", va="center", fontsize=8.5, color=TEXT_DARK, zorder=3)
    bg.text(0.280, 0.150, "99.8% missed (0.002)", ha="right", va="center", fontsize=8.5, fontweight="bold", color=RED, zorder=3)
    bg.text(0.046, 0.112, "• Tail Recall (all 6 sets):", ha="left", va="center", fontsize=8.5, color=TEXT_DARK, zorder=3)
    bg.text(0.280, 0.112, "0.63–0.79 → 0.00–0.02", ha="right", va="center", fontsize=8.5, fontweight="bold", color=RED, zorder=3)
    bg.text(0.046, 0.076, "• Macro-AUC collapse:", ha="left", va="center", fontsize=8.5, color=TEXT_DARK, zorder=3)
    bg.text(0.280, 0.076, "0.90–0.99 → 0.38–0.67", ha="right", va="center", fontsize=8.5, fontweight="bold", color=RED, zorder=3)

    # =====================================================================
    # CONTENT — COLUMN 2: REAL DATA MINI-PLOTS (BARS + STEP PROBE)
    # =====================================================================
    # Top mini-plot: DermaMNIST-224 Component + Double-Control Recall
    ax_bar = fig.add_axes([0.378, 0.485, 0.282, 0.265])
    c_main = cells["dermamnist_224_resnet18_weighted_ce_both_native_ks0.05"]
    c_flip = cells["dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05"]
    c_noise = cells["dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.05"]

    bar_labels = ["Clean\n($W$)", "Flip-Only\n($I, \\sigma{=}0$)", "Permuted\n($P$)", "Tail-Unif.\n($U_{\\mathrm{tail}}$)", "Noise-Only\n($I$)"]
    bar_vals = [
        c_main["arms"]["W"]["tail_macro_recall"]["mean"],
        c_flip["arms"]["I"]["tail_macro_recall"]["mean"],
        c_main["arms"]["P"]["tail_macro_recall"]["mean"],
        c_main["arms"]["U_tail"]["tail_macro_recall"]["mean"],
        c_noise["arms"]["I"]["tail_macro_recall"]["mean"],
    ]
    bar_cols = [BLUE, TEAL, "#16A34A", PURPLE, RED]
    xb = np.arange(len(bar_labels))
    bars = ax_bar.bar(xb, bar_vals, width=0.60, color=bar_cols, edgecolor="black", linewidth=0.6, zorder=3)
    for b, v in zip(bars, bar_vals):
        lbl_v = f"{v:.3f}" if 0 < v < 0.01 else f"{v:.2f}"
        ax_bar.text(b.get_x() + b.get_width() / 2.0, v + 0.03, lbl_v,
                    ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=TEXT_DARK)
    ax_bar.set_xticks(xb)
    ax_bar.set_xticklabels(bar_labels, fontsize=7.4)
    ax_bar.set_ylim(0, 1.02)
    ax_bar.set_ylabel("Tail Macro-Recall", fontsize=8.2, fontweight="bold")
    ax_bar.set_title("DermaMNIST-224: Noise Drives 100% of Collapse", fontsize=8.8, fontweight="bold", color=NAVY, pad=6)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="y", alpha=0.25, linestyle="--")
    ax_bar.set_facecolor("white")

    # Bottom mini-plot: Softmax Non-Tail Noise Probe G(sigma)
    ax_g = fig.add_axes([0.378, 0.115, 0.282, 0.265])
    sig_keys = ["0.00", "0.01", "0.02", "0.04", "0.08", "0.12", "0.20"]
    sig_vals = np.array([float(s) for s in sig_keys])
    for ak, lbl, col, ls in [
        ("I", "ACA (I)", RED, "-"),
        ("P", "Permuted (P)", TEAL, "--"),
        ("W", "Clean (W)", BLUE, ":"),
    ]:
        gv = np.array([c_main["arms"][ak]["probe_G_softmax"][sk]["mean"] for sk in sig_keys])
        ax_g.plot(sig_vals, gv, marker="o", markersize=3.8, linewidth=1.8, linestyle=ls, color=col, label=lbl, zorder=4)
    ax_g.axvspan(0.0125, 0.0430, color="#FDEBD0", alpha=0.70, zorder=1)
    ax_g.axhline(0.0, color="black", lw=0.7, ls=":")
    ax_g.annotate("Step jump +0.99\nat σ = 0.04!", xy=(0.04, 0.991), xytext=(0.082, 0.62),
                  arrowprops=dict(arrowstyle="->", color=RED, lw=1.2),
                  fontsize=7.8, fontweight="bold", color=RED)
    ax_g.set_xlim(-0.005, 0.208)
    ax_g.set_ylim(-0.12, 1.12)
    ax_g.set_xlabel(r"Injected Probe Noise $\sigma_{\mathrm{probe}}$", fontsize=8.2, fontweight="bold")
    ax_g.set_ylabel(r"Probe Shift $G(\sigma)$", fontsize=8.2, fontweight="bold")
    ax_g.set_title(r"Non-Tail Softmax Probe $G(\sigma)$ Exposes Detector", fontsize=8.8, fontweight="bold", color=NAVY, pad=6)
    ax_g.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.4)
    ax_g.spines["top"].set_visible(False)
    ax_g.spines["right"].set_visible(False)
    ax_g.grid(alpha=0.25, linestyle="--")
    ax_g.set_facecolor("white")

    # =====================================================================
    # CONTENT — COLUMN 3: HIDDEN POST-ANNEALING TRAP + SAFEGUARDS
    # =====================================================================
    # Top mini-plot: Clean Recovery vs Dormant Shortcut G(0.08)
    ax_tr = fig.add_axes([0.742, 0.455, 0.228, 0.295])
    cats = ["Clean Tail\nRecall", "Dormant Probe\nG(0.08)"]
    raw_i = [
        c_main["arms"]["I"]["tail_macro_recall"]["mean"],
        c_main["arms"]["I"]["probe_G_softmax"]["0.08"]["mean"],
    ]
    post_ann = [
        c_main["arms"]["I"]["reversibility"]["late_annealing_tail_recall"]["mean"],
        c_main["arms"]["I"]["reversibility"]["late_annealing_G_0.08"]["mean"],
    ]
    clean_w = [
        c_main["arms"]["W"]["tail_macro_recall"]["mean"],
        max(0.0, c_main["arms"]["W"]["probe_G_softmax"]["0.08"]["mean"]),
    ]
    xt = np.arange(2)
    wt = 0.24
    ax_tr.bar(xt - wt, raw_i, width=wt * 0.9, color=RED, edgecolor="black", lw=0.55, label="Raw ACA (I)", zorder=3)
    b_an = ax_tr.bar(xt, post_ann, width=wt * 0.9, color=AMBER, edgecolor="black", lw=0.55, hatch="//", label="Post-Anneal", zorder=3)
    ax_tr.bar(xt + wt, clean_w, width=wt * 0.9, color=BLUE, edgecolor="black", lw=0.55, label="Clean (W)", zorder=3)
    ax_tr.text(b_an[0].get_x() + b_an[0].get_width() / 2.0, post_ann[0] + 0.03, "0.77\n(Fixed!)",
               ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=TEAL)
    ax_tr.text(b_an[1].get_x() + b_an[1].get_width() / 2.0, post_ann[1] + 0.03, "+0.79\n(TRAP!)",
               ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=RED)
    ax_tr.axhline(0.10, color="#444444", ls="--", lw=0.9, zorder=4)
    ax_tr.set_xticks(xt)
    ax_tr.set_xticklabels(cats, fontsize=8.0, fontweight="bold")
    ax_tr.set_ylim(0, 1.15)
    ax_tr.set_title("Clean Annealing Hides Dormant Trap", fontsize=8.7, fontweight="bold", color=AMBER, pad=6)
    ax_tr.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, frameon=False, fontsize=6.9, handlelength=1.2)
    ax_tr.spines["top"].set_visible(False)
    ax_tr.spines["right"].set_visible(False)
    ax_tr.grid(axis="y", alpha=0.25, linestyle="--")
    ax_tr.set_facecolor("white")

    # Bottom Emerald Card: Actionable Clinical Safeguards
    draw_card(bg, 0.715, 0.048, 0.255, 0.318, fc=TEAL_LIGHT, ec=TEAL, lw=1.4, rad=0.010, z=2)
    bg.text(0.8425, 0.343, "CLINICAL AI SAFEGUARDS", ha="center", va="center",
            fontsize=9.4, fontweight="bold", color=TEAL, zorder=3)
    bg.plot([0.730, 0.955], [0.322, 0.322], color=TEAL, alpha=0.35, lw=1.0, transform=bg.transAxes, zorder=3)

    rules = [
        ("✓ Enforce I(Y; σ) = 0", "Never index pixel noise, blur,\nor intensity by class label."),
        ("✓ Safe Rebalancing", "Pair shuffled/uniform aug. (P)\nwith Balanced Softmax or cRT."),
        ("✓ Mandatory Probe Audit", "Verify |G(σ)| ≤ 0.10 across\nσ ∈ [0.02, 0.12] before release."),
    ]
    y_cur = 0.304
    for title_r, desc_r in rules:
        bg.text(0.728, y_cur, title_r, ha="left", va="top", fontsize=8.4, fontweight="bold", color=NAVY, zorder=3)
        bg.text(0.742, y_cur - 0.024, desc_r, ha="left", va="top", fontsize=7.7, color=TEXT_DARK, linespacing=1.18, zorder=3)
        y_cur -= 0.083

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / "graphical_abstract.png"
    pdf_path = OUT_DIR / "graphical_abstract.pdf"
    tif_path = OUT_DIR / "graphical_abstract.tif"

    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    # Convert PNG to flattened RGB TIFF (300 DPI, LZW compressed, no alpha) per TSP guidelines
    with Image.open(png_path) as im:
        im.convert("RGB").save(tif_path, dpi=(300, 300), compression="tiff_lzw")

    print(f"Saved Graphical Abstract: {png_path}, {pdf_path}, {tif_path}")


if __name__ == "__main__":
    main()
