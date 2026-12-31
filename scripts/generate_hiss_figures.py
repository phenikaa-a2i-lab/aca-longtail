"""Generate Figures 2-5 (300-DPI vector PDF + PNG) for the HISS Springer Nature manuscript.

Reads strictly from:
  - `experiments_real/results/summary_tables.json` (297 original MedMNIST+ runs)
  - `experiments_real/results_hiss/summary_hiss.json` (81 HISS extension runs)
and writes into `paper_hiss/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORIG_SUMMARY = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results/summary_tables.json")
HISS_SUMMARY = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss/summary_hiss.json")
OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/paper_hiss/figures")

# Okabe-Ito colorblind-safe publication palette
C_W = "#2B5B84"       # Deep steel blue (Clean baseline W)
C_I = "#D55E00"       # Vermilion (ACA Indexed I)
C_P = "#009E73"       # Bluish green (Permuted control P)
C_UT = "#CC79A7"      # Muted magenta (Tail-Uniform U_tail)
C_UM = "#E69F00"      # Amber (Uniform noise shift L_tail)
C_LA = "#8C564B"      # Warm brown (Late annealing — unsafe trap)
C_UA = "#56B4E9"      # Sky blue (Uniform-noise annealing ablation)
C_NCA = "#047857"     # Emerald green (NCA Cure — certified safe)
C_VIT = "#6A3D9A"     # Deep purple (ViT-B/16)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.2,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.labelsize": 9.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.1,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.23,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def add_panel(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.07) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.2, fontweight="bold", va="bottom", ha="left")


def make_fig2_double_control_and_arch(orig: dict, hiss: dict) -> None:
    """Fig 2: Double-Control attribution across resolution, loss, and architecture (SmallCNN, RN18, RN50, ViT-B/16)."""
    selected = [
        (orig, "dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "D-28\nCNN\nWCE"),
        (orig, "dermamnist_28_small_cnn_balanced_softmax_both_native_ks0.05", "D-28\nCNN\nBS"),
        (orig, "dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "D-224\nRN-18\nWCE"),
        (orig, "dermamnist_224_resnet18_balanced_softmax_both_native_ks0.05", "D-224\nRN-18\nBS"),
        (hiss, "expB_derma224_resnet50_wce", "D-224\nRN-50\nWCE"),
        (hiss, "expB_derma224_vit_b_16_wce", "D-224\nViT-B/16\nWCE"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})
    x = np.arange(len(selected))
    labels = [lbl for _, _, lbl in selected]

    # Panel (a)
    arm_specs = [
        ("W", "Clean ($W$)", C_W, ""),
        ("I", "ACA Indexed ($I$)", C_I, ""),
        ("P", "Permuted ($P$)", C_P, "//"),
        ("U_tail", r"Tail-Uniform ($U_{\mathrm{tail}}$)", C_UT, ".."),
    ]
    w = 0.195
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (ak, albl, col, hat), off in zip(arm_specs, offs):
        means = [src[ck]["arms"][ak]["tail_macro_recall"]["mean"] for src, ck, _ in selected]
        stds = [src[ck]["arms"][ak]["tail_macro_recall"]["std"] for src, ck, _ in selected]
        bars = ax1.bar(
            x + off, means, width=w * 0.92, yerr=stds, capsize=2.2,
            color=col, edgecolor="black", lw=0.55, hatch=hat,
            error_kw={"elinewidth": 0.85, "ecolor": "#222222"}, label=albl, zorder=3,
        )
        if ak == "I":
            for b, mv, sd in zip(bars, means, stds):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, mv + sd + 0.025, f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_I,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax1.axvline(1.5, color="#888888", linestyle=":", lw=1.0, zorder=2)
    ax1.axvline(4.5, color="#888888", linestyle=":", lw=1.0, zorder=2)
    ax1.text(0.5, 1.02, "28px Scratch", ha="center", va="top", fontsize=7.9, color="#333333", style="italic")
    ax1.text(3.0, 1.02, "224px Pretrained CNNs", ha="center", va="top", fontsize=7.9, color="#333333", style="italic")
    ax1.text(5.0, 1.02, "Transformer", ha="center", va="top", fontsize=7.9, color=C_VIT, style="italic", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.9)
    ax1.set_ylabel("Clean-Test Tail Macro-Recall")
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("Clean Tail Recall Across Regimes & Architectures")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    add_panel(ax1, "(a)", x=-0.10, y=1.06)

    # Panel (b)
    w2 = 0.255
    s_perm = [src[ck]["decomposition"]["S_perm"] for src, ck, _ in selected]
    sp_lo = [s_perm[i] - selected[i][0][selected[i][1]]["paired_bootstrap"]["S_perm_P_minus_I"]["ci_low"] for i in range(len(selected))]
    sp_hi = [selected[i][0][selected[i][1]]["paired_bootstrap"]["S_perm_P_minus_I"]["ci_high"] - s_perm[i] for i in range(len(selected))]

    s_tail = [src[ck]["decomposition"]["S_tail"] for src, ck, _ in selected]
    st_lo = [s_tail[i] - selected[i][0][selected[i][1]]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_low"] for i in range(len(selected))]
    st_hi = [selected[i][0][selected[i][1]]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_high"] - s_tail[i] for i in range(len(selected))]

    l_tail = [src[ck]["decomposition"]["L_tail"] for src, ck, _ in selected]

    ax2.bar(
        x - w2, s_perm, width=w2 * 0.90, yerr=[sp_lo, sp_hi], capsize=2.2,
        color=C_P, edgecolor="black", lw=0.55, error_kw={"elinewidth": 0.85},
        label=r"Shortcut vs. Permuted ($S_{\mathrm{perm}} = P - I$)", zorder=3,
    )
    ax2.bar(
        x, s_tail, width=w2 * 0.90, yerr=[st_lo, st_hi], capsize=2.2,
        color=C_UT, edgecolor="black", lw=0.55, error_kw={"elinewidth": 0.85},
        label=r"Shortcut vs. Tail-Uniform ($S_{\mathrm{tail}} = U_{\mathrm{tail}} - I$)", zorder=3,
    )
    ax2.bar(
        x + w2, l_tail, width=w2 * 0.90, color=C_UM, edgecolor="black", lw=0.55, hatch="//",
        label=r"Uniform Noise Shift ($L_{\mathrm{tail}} = W - U_{\mathrm{tail}}$)", zorder=3,
    )

    for i, (src, ck, _) in enumerate(selected):
        ph = src[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"].get("p_holm", 1.0)
        hi = src[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_high"]
        if ph < 0.05 and s_tail[i] > 0:
            ax2.text(x[i], hi + 0.02, "*", ha="center", va="bottom", fontsize=11.0, fontweight="bold")

    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axvline(1.5, color="#888888", linestyle=":", lw=1.0, zorder=2)
    ax2.axvline(4.5, color="#888888", linestyle=":", lw=1.0, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.9)
    ax2.set_ylabel("Attribution Effect Size (Recall Diff.)")
    ax2.set_ylim(-0.14, 1.00)
    ax2.set_title("Double-Control Decomposition (95% Bootstrap CI)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False)
    add_panel(ax2, "(b)", x=-0.12, y=1.06)

    fig.subplots_adjust(wspace=0.28, bottom=0.33)
    save_fig(fig, "fig2_double_control_and_arch")


def make_fig3_probe_G_and_oracle(orig: dict, hiss: dict) -> None:
    """Fig 3: Non-tail softmax probe G(sigma) at ks=0.05 (RN18 & ViT-B/16), ks=0.20 shift, and oracle recovery."""
    sig_keys = ["0.00", "0.01", "0.02", "0.04", "0.08", "0.12", "0.20"]
    sig_vals = np.array([float(s) for s in sig_keys])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.25), gridspec_kw={"width_ratios": [1.05, 1.05, 1.12]})

    # Panel (a): Derma-224 ks=0.05 (RN18 W/I/P/U + ViT-B/16 Arm I)
    c05 = orig["dermamnist_224_resnet18_weighted_ce_both_native_ks0.05"]
    for ak, lbl, col, ls in [
        ("I", "RN-18 ACA ($I$)", C_I, "-"),
        ("P", "RN-18 Permuted ($P$)", C_P, "--"),
        ("U_tail", r"RN-18 $U_{\mathrm{tail}}$", C_UT, "-."),
        ("W", "RN-18 Clean ($W$)", C_W, ":"),
    ]:
        g = c05["arms"][ak]["probe_G_softmax"]
        y = np.array([g[sk]["mean"] for sk in sig_keys])
        sd = np.array([g[sk]["std"] for sk in sig_keys])
        ax1.plot(sig_vals, y, marker="o", ms=4.0, lw=1.75, ls=ls, color=col, label=lbl, zorder=4)
        ax1.fill_between(sig_vals, y - sd, y + sd, color=col, alpha=0.12, zorder=3)

    # Overlay ViT-B/16 Arm I
    gv = hiss["expB_derma224_vit_b_16_wce"]["arms"]["I"]["probe_G_softmax"]
    yv = np.array([gv[sk]["mean"] for sk in sig_keys])
    ax1.plot(sig_vals, yv, marker="s", ms=4.2, lw=1.8, ls="-", color=C_VIT, label="ViT-B/16 ACA ($I$)", zorder=5)

    ax1.axvspan(0.0125, 0.0430, color="#FDEBD0", alpha=0.55, zorder=1, label=r"$[\sigma_{\mathrm{h}}, \sigma_{\mathrm{t}}]$ band")
    ax1.axhline(0.0, color="black", lw=0.75, ls=":")
    ax1.set_xlabel(r"Injected Probe Noise $\sigma_{\mathrm{probe}}$")
    ax1.set_ylabel(r"Non-Tail Tail-Mass Shift $G(\sigma)$")
    ax1.set_xlim(-0.005, 0.208)
    ax1.set_ylim(-0.32, 1.12)
    ax1.set_title(r"Derma-224 ($\kappa_\sigma=0.05$): RN-18 & ViT")
    ax1.annotate(
        r"Step jump $\approx +0.99$" + "\n(both CNN & ViT)",
        xy=(0.04, 0.991), xytext=(0.072, 0.66),
        arrowprops=dict(arrowstyle="->", color=C_I, lw=1.2),
        fontsize=7.8, fontweight="bold", color=C_I,
    )
    add_panel(ax1, "(a)", x=-0.14, y=1.08)

    # Panel (b): Derma-224 ks=0.20 threshold tracking
    c20 = orig["dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20"]
    for ak, lbl, col, ls in [
        ("I", "ACA ($I$)", C_I, "-"),
        ("P", "Permuted ($P$)", C_P, "--"),
        ("U_tail", r"$U_{\mathrm{tail}}$", C_UT, "-."),
        ("W", "Clean ($W$)", C_W, ":"),
    ]:
        g = c20["arms"][ak]["probe_G_softmax"]
        y = np.array([g[sk]["mean"] for sk in sig_keys])
        sd = np.array([g[sk]["std"] for sk in sig_keys])
        ax2.plot(sig_vals, y, marker="o", ms=4.0, lw=1.75, ls=ls, color=col, zorder=4)
        ax2.fill_between(sig_vals, y - sd, y + sd, color=col, alpha=0.12, zorder=3)
    ax2.axvspan(0.0200, 0.1420, color="#FDEBD0", alpha=0.55, zorder=1)
    ax2.axhline(0.0, color="black", lw=0.75, ls=":")
    ax2.set_xlabel(r"Injected Probe Noise $\sigma_{\mathrm{probe}}$")
    ax2.set_xlim(-0.005, 0.208)
    ax2.set_ylim(-0.32, 1.12)
    ax2.set_title(r"Derma-224 ($\kappa_\sigma=0.20$): Threshold Shift")
    ax2.annotate(
        "Threshold tracks\n" + r"$\sigma \in (0.08, 0.12)$" + "\n" + r"($G: +0.01 \rightarrow +0.95$)",
        xy=(0.12, 0.949), xytext=(0.012, 0.56),
        arrowprops=dict(arrowstyle="->", color=C_I, lw=1.2),
        fontsize=7.7, fontweight="bold", color=C_I,
    )
    add_panel(ax2, "(b)", x=-0.12, y=1.08)

    # Panel (c): Oracle recovery across CNN, ViT, Speckle, Poisson, Flip-Only, Photometric
    ora_items = [
        (orig, "dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "D-224 RN18\n(Gaussian)"),
        (hiss, "expB_derma224_vit_b_16_wce", "D-224 ViT\n(Gaussian)"),
        (hiss, "expC_breast224_speckle", "Breast-224\n(Speckle-Like)"),
        (hiss, "expC_pneu224_poisson", "Pneu-224\n(Poisson-Like)"),
        (hiss, "expC_derma224_photometric", "D-224 RN18\n(Photometric)"),
        (orig, "dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05", "D-224 RN18\n(Flip-Only)"),
    ]
    yp = np.arange(len(ora_items))
    bh = 0.26
    vI = [s[ck]["arms"]["I"]["oracle_delta_argmax"]["mean"] for s, ck, _ in ora_items]
    vP = [s[ck]["arms"]["P"]["oracle_delta_argmax"]["mean"] for s, ck, _ in ora_items]
    vU = [s[ck]["arms"]["U_tail"]["oracle_delta_argmax"]["mean"] for s, ck, _ in ora_items]

    ax3.barh(yp - bh, vI, height=bh * 0.90, color=C_I, edgecolor="black", lw=0.5, zorder=3)
    ax3.barh(yp, vP, height=bh * 0.90, color=C_P, edgecolor="black", lw=0.5, zorder=3)
    ax3.barh(yp + bh, vU, height=bh * 0.90, color=C_UT, edgecolor="black", lw=0.5, zorder=3)
    for i, val in enumerate(vI):
        if val > 0.2:
            ax3.text(val + 0.02, yp[i] - bh, f"+{val:.2f}", va="center", ha="left", fontsize=7.2, fontweight="bold", color=C_I)
        else:
            ax3.text(max(val, 0.0) + 0.03, yp[i] - bh, f"{val:+.2f}", va="center", ha="left", fontsize=7.0, color="#444444")

    ax3.axvline(0.0, color="black", lw=0.8)
    ax3.axhline(3.5, color="#888888", ls=":", lw=1.0)
    ax3.set_yticks(yp)
    ax3.set_yticklabels([lbl for _, _, lbl in ora_items], fontsize=7.7)
    ax3.invert_yaxis()
    ax3.set_xlim(-0.22, 1.24)
    ax3.set_xlabel(r"Oracle Recovery $\Delta_{\mathrm{ora}}$ (Argmax Recall)")
    ax3.set_title("Oracle Noise-Injection Recovery")
    add_panel(ax3, "(c)", x=-0.16, y=1.08)

    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.03), ncol=6, frameon=False, fontsize=8.0)
    fig.subplots_adjust(wspace=0.40, bottom=0.19)
    save_fig(fig, "fig3_probe_G_and_oracle")


def make_fig4_clinical_taxonomy(orig: dict, hiss: dict) -> None:
    """Fig 4: (a) Perturbation Taxonomy (High-Frequency Sensor Noise vs Low-Frequency Geometric/Photometric);
              (b) Cross-Modality Macro-AUC & Clean Tail Recall across all 6 MedMNIST+ cohorts + clinical physics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.6), gridspec_kw={"width_ratios": [1.08, 1.05]})

    # Panel (a): Taxonomy on 224px pretrained ResNet-18
    tax_items = [
        (orig, "dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.05", "Gaussian\nNoise\n(Derma)"),
        (hiss, "expC_breast224_speckle", "Speckle-Like\nNoise\n(Breast)"),
        (hiss, "expC_pneu224_poisson", "Poisson-Like\nNoise\n(Pneu)"),
        (hiss, "expC_derma224_photometric", "Brightness/\nContrast\n(Derma)"),
        (orig, "dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05", "Horiz.\nFlip\n(Derma)"),
        (orig, "pneumoniamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05", "Horiz.\nFlip\n(CXR*)"),
    ]
    xt = np.arange(len(tax_items))
    wt = 0.25
    for idx_a, (ak, albl, col, hat) in enumerate([
        ("W", "Clean ($W$)", C_W, ""),
        ("I", "ACA Indexed ($I$)", C_I, ""),
        ("P", "Permuted ($P$)", C_P, "//"),
    ]):
        off = (idx_a - 1) * wt
        vals = [s[ck]["arms"][ak]["tail_macro_recall"]["mean"] for s, ck, _ in tax_items]
        sds = [s[ck]["arms"][ak]["tail_macro_recall"]["std"] for s, ck, _ in tax_items]
        bars = ax1.bar(
            xt + off, vals, width=wt * 0.90, yerr=sds, capsize=2.2,
            color=col, edgecolor="black", lw=0.55, hatch=hat,
            error_kw={"elinewidth": 0.85}, label=albl, zorder=3,
        )
        if ak == "I":
            for b, mv, sd in zip(bars, vals, sds):
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, mv + sd + 0.025, f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                    color=C_I if mv < 0.1 else "#065F46",
                    bbox=dict(boxstyle="round,pad=0.09", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax1.axvline(2.5, color="#374151", ls="--", lw=1.25, zorder=2)
    ax1.axvspan(-0.5, 2.5, color="#FEF2F2", alpha=0.45, zorder=0)
    ax1.axvspan(2.5, 5.5, color="#ECFDF5", alpha=0.45, zorder=0)
    ax1.text(1.0, 1.03, "High-Freq. Pixel Noise\n(100% Collapse)", ha="center", va="top",
             fontsize=8.1, fontweight="bold", color="#991B1B")
    ax1.text(4.0, 1.03, "Low-Freq. / Variance-Preserving\n(Zero Collapse)", ha="center", va="top",
             fontsize=8.1, fontweight="bold", color="#065F46")
    ax1.set_xticks(xt)
    ax1.set_xticklabels([lbl for _, _, lbl in tax_items], fontsize=7.8)
    ax1.set_xlim(-0.5, 5.5)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Clean-Test Tail Macro-Recall")
    ax1.set_title("Mechanistic Perturbation Taxonomy (224px ResNet-18)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
    add_panel(ax1, "(a)", x=-0.10, y=1.06)

    # Panel (b): Cross-Modality Macro-AUC & tail recall markers across 6 MedMNIST+ cohorts + clinical noise
    mods = [
        (orig, "dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Derma\n28px"),
        (orig, "dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Derma\n224px"),
        (orig, "pneumoniamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Pneu\n28px"),
        (orig, "pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Pneu\n224px"),
        (orig, "breastmnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Breast\n28px"),
        (orig, "breastmnist_224_resnet18_weighted_ce_both_native_ks0.05", "Breast\n224px"),
    ]
    xm = np.arange(len(mods))
    wm = 0.25
    for idx_a, (ak, albl, col, hat) in enumerate([
        ("W", "Clean ($W$) AUC", C_W, ""),
        ("I", "ACA ($I$) AUC", C_I, ""),
        ("P", "Permuted ($P$) AUC", C_P, "//"),
    ]):
        off = (idx_a - 1) * wm
        aucs = [s[ck]["arms"][ak]["macro_auc"]["mean"] for s, ck, _ in mods]
        recs = [s[ck]["arms"][ak]["tail_macro_recall"]["mean"] for s, ck, _ in mods]
        ax2.bar(xm + off, aucs, width=wm * 0.90, color=col, edgecolor="black", lw=0.55, hatch=hat, label=albl, zorder=3)
        if ak in ("W", "I"):
            ax2.scatter(
                xm + off, recs, marker="D", s=26, facecolor="white", edgecolor="black", lw=0.95, zorder=5,
                label="Tail Recall ($W$, $I$)" if ak == "W" else None,
            )

    ax2.axhline(0.50, color="#666666", ls=":", lw=1.0, label="Chance AUC (0.50)")
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, _, lbl in mods], fontsize=8.0)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Macro-AUC (Bars) / Tail Recall (Diamonds)")
    ax2.set_title("Cross-Modality Replication (Six MedMNIST+ Cohorts)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    add_panel(ax2, "(b)", x=-0.12, y=1.06)

    fig.subplots_adjust(wspace=0.25, bottom=0.32)
    save_fig(fig, "fig4_clinical_perturbations_taxonomy")


def make_fig5_remediation_nca_and_calibration(hiss: dict) -> None:
    """Fig 5: (a) Clean Tail Recall Recovery; (b) Off-Manifold Probe max|G| vs 0.10 Safety Gate;
              (c) Clinical Calibration (ECE-15) across Raw I, Late Annealing, Uniform Annealing, NCA Cure, and Clean W."""
    items = [
        ("expA_derma224_wce", "D-224\nRN18\nWCE"),
        ("expA_derma224_bs", "D-224\nRN18\nBS"),
        ("expB_derma224_resnet50_wce", "D-224\nRN50\nWCE"),
        ("expB_derma224_vit_b_16_wce", "D-224\nViT\nWCE"),
        ("expA_pneu224_wce", "Pneu\n224\nGauss"),
        ("expC_pneu224_poisson", "Pneu\n224\nPois"),
        ("expA_breast224_wce", "Breast\n224\nGauss"),
        ("expC_breast224_speckle", "Breast\n224\nSpeck"),
        ("expA_derma28_wce", "D-28\nCNN\nWCE"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12.6, 9.6), sharex=True)
    x = np.arange(len(items))
    labels = [lbl for _, lbl in items]
    w = 0.165

    # Helper to pull metrics across 5 methods
    def get_series(metric_clean: str, metric_rem: str):
        raw_I = [hiss[ck]["arms"]["I"][metric_clean]["mean"] for ck, _ in items]
        la = [hiss[ck]["arms"]["I"]["remediation"]["late_annealing"][metric_rem]["mean"] for ck, _ in items]
        ua = [hiss[ck]["arms"]["I"]["remediation"]["uniform_noise_annealing"][metric_rem]["mean"] for ck, _ in items]
        nca = [hiss[ck]["arms"]["I"]["remediation"]["nca_cure"][metric_rem]["mean"] for ck, _ in items]
        cl_W = [hiss[ck]["arms"]["W"][metric_clean]["mean"] for ck, _ in items]
        return raw_I, la, ua, nca, cl_W

    # Panel (a): Clean Tail Macro-Recall
    rI, rLA, rUA, rNCA, rW = get_series("tail_macro_recall", "tail_macro_recall")
    specs = [
        (rI, "Raw ACA ($I$)", C_I, "", -2 * w),
        (rLA, "Late Annealing (Trap)", C_LA, "//", -1 * w),
        (rUA, r"Uniform-Noise Ann. ($\lambda=0$)", C_UA, "..", 0 * w),
        (rNCA, r"NCA ($\lambda=2.0$, Ours)", C_NCA, "", 1 * w),
        (rW, "Clean Baseline ($W$)", C_W, "", 2 * w),
    ]
    for vals, lbl, col, hat, off in specs:
        ax1.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="black", lw=0.5, hatch=hat, label=lbl, zorder=3)
    ax1.axvline(7.5, color="#888888", ls=":", lw=1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_ylabel("Clean Tail Recall")
    ax1.set_title("Post-Training Remediation: Clean Tail Recall Recovery Across Architectures & Modalities")
    add_panel(ax1, "(a)", x=-0.075, y=1.04)

    # Panel (b): Peak Off-Manifold Probe Shift max|G(sigma)| across clinical band
    def max_g_raw(ck: str) -> float:
        g = hiss[ck]["arms"]["I"]["probe_G_softmax"]
        smax = 0.20 if "speckle" in ck else (0.15 if "poisson" in ck else 0.12)
        return max(abs(v["mean"]) for k, v in g.items() if 0.0 < float(k) <= smax + 1e-6)

    gI = [max_g_raw(ck) for ck, _ in items]
    gLA = [hiss[ck]["arms"]["I"]["remediation"]["late_annealing"]["max_abs_G_band"]["mean"] for ck, _ in items]
    gUA = [hiss[ck]["arms"]["I"]["remediation"]["uniform_noise_annealing"]["max_abs_G_band"]["mean"] for ck, _ in items]
    gNCA = [hiss[ck]["arms"]["I"]["remediation"]["nca_cure"]["max_abs_G_band"]["mean"] for ck, _ in items]

    w_b = 0.195
    for vals, col, hat, off in [
        (gI, C_I, "", -1.5 * w_b),
        (gLA, C_LA, "//", -0.5 * w_b),
        (gUA, C_UA, "..", 0.5 * w_b),
        (gNCA, C_NCA, "", 1.5 * w_b),
    ]:
        bars = ax2.bar(x + off, vals, width=w_b * 0.90, color=col, edgecolor="black", lw=0.5, hatch=hat, zorder=3)
        if col == C_NCA:
            for b, mv in zip(bars, vals):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0, mv + 0.025, f"{mv:.3f}",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_NCA, rotation=0,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax2.axhline(0.10, color="#DC2626", ls="--", lw=1.4, zorder=4)
    ax2.axhspan(0.0, 0.10, color="#ECFDF5", alpha=0.65, zorder=1)
    ax2.annotate(
        r"Safety Gate Ceiling ($|G| \leq 0.10$)",
        xy=(5.25, 0.10), xytext=(5.25, 0.44),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.25),
        color="#B91C1C", fontsize=8.2, fontweight="bold", ha="center", va="bottom",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
        zorder=7,
    )
    ax2.axvline(7.5, color="#888888", ls=":", lw=1.0)
    ax2.set_ylim(0.0, 1.13)
    ax2.set_ylabel(r"Peak Probe $\max |G(\sigma)|$")
    ax2.set_title("Dormant Shortcut Suppression: Late Annealing Fails Gate vs. NCA Passes 100% of 224px Models")
    add_panel(ax2, "(b)", x=-0.075, y=1.04)

    # Panel (c): Clinical Calibration (15-bin ECE, lower is better)
    eI, eLA, eUA, eNCA, eW = get_series("ece_15", "ece_15")
    for vals, col, hat, off in [
        (eI, C_I, "", -2 * w),
        (eLA, C_LA, "//", -1 * w),
        (eUA, C_UA, "..", 0 * w),
        (eNCA, C_NCA, "", 1 * w),
        (eW, C_W, "", 2 * w),
    ]:
        ax3.bar(x + off, vals, width=w * 0.90, color=col, edgecolor="black", lw=0.5, hatch=hat, zorder=3)

    ax3.axvline(7.5, color="#888888", ls=":", lw=1.0)
    ax3.text(3.5, 0.435, "224×224 Pretrained Models (27/27 NCA Runs Pass Safety Gate)", ha="center", va="top",
             fontsize=8.3, style="italic", color="#065F46", fontweight="bold")
    ax3.text(8.0, 0.435, "28px\nScratch", ha="center", va="top", fontsize=7.6, style="italic", color="#444444")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_ylim(0.0, 0.46)
    ax3.set_ylabel("ECE-15 (Lower = Better)")
    ax3.set_title("Clinical Probability Calibration (15-Bin Expected Calibration Error)")
    add_panel(ax3, "(c)", x=-0.075, y=1.04)

    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", bbox_to_anchor=(0.5, 0.025), ncol=5, frameon=False, fontsize=8.3)
    fig.subplots_adjust(hspace=0.30, bottom=0.09)
    save_fig(fig, "fig5_remediation_nca_and_calibration")


def main() -> None:
    configure_style()
    orig = json.loads(ORIG_SUMMARY.read_text(encoding="utf-8"))["cells"]
    hiss = json.loads(HISS_SUMMARY.read_text(encoding="utf-8"))["cells"]

    make_fig2_double_control_and_arch(orig, hiss)
    make_fig3_probe_G_and_oracle(orig, hiss)
    make_fig4_clinical_taxonomy(orig, hiss)
    make_fig5_remediation_nca_and_calibration(hiss)
    print(f"Generated Figs 2-5 (PDF + 300-DPI PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
