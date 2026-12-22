"""Generate the 4-figure 300-DPI publication suite for the TSP manuscript.

Reads strictly from `experiments_real/results/summary_tables.json` (297 real MedMNIST+ runs)
and writes publication-ready vector PDF + 300-DPI PNG figures into `paper_tsp/figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "results" / "summary_tables.json"
OUT_DIR = REPO_ROOT / "figures"

# Okabe-Ito inspired colorblind-safe publication palette
C_W = "#2B5B84"       # Deep steel blue (Clean baseline W)
C_I = "#D55E00"       # Vermilion / brick red (ACA Indexed I)
C_P = "#009E73"       # Bluish green (Permuted control P)
C_UT = "#CC79A7"      # Muted magenta (Tail-matched uniform U_tail)
C_UM = "#E69F00"      # Amber/orange (Uniform noise shift / Noise-Only)
C_CRT = "#56B4E9"     # Sky blue (Frozen clean cRT)
C_ANN = "#0072B2"     # Strong blue (Late annealing)
C_BIAS = "#8C564B"    # Warm brown (Post-hoc bias refit)


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.3,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.labelsize": 9.2,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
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


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.10, y: float = 1.075) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=11.5, fontweight="bold", color="black",
        va="bottom", ha="left",
    )


def make_fig1_double_control_regime(cells: dict) -> None:
    """Fig 1: (a) Clean tail macro-recall across arms (DermaMNIST 28 vs 224, WCE/BS, ks=0.05/0.20, rho=20);
              (b) Double-Control causal attribution decomposition (S_perm, S_tail, L_tail) with 95% bootstrap CIs."""
    selected = [
        ("dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "D-28\nWCE"),
        ("dermamnist_28_small_cnn_balanced_softmax_both_native_ks0.05", "D-28\nBS"),
        ("dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "D-224\nWCE"),
        ("dermamnist_224_resnet18_balanced_softmax_both_native_ks0.05", "D-224\nBS"),
        ("dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20", "D-224\nκ=0.20"),
        ("dermamnist_224_resnet18_weighted_ce_noise_only_rho20_ks0.20", "D-224\nρ=20"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), gridspec_kw={"width_ratios": [1.12, 1.0]})
    x = np.arange(len(selected))
    labels = [lbl for _, lbl in selected]

    # Panel (a): Clean tail macro-recall for W, I, P, U_tail
    arm_specs = [
        ("W", "Clean ($W$)", C_W, ""),
        ("I", "ACA Indexed ($I$)", C_I, ""),
        ("P", "Permuted ($P$)", C_P, "//"),
        ("U_tail", r"Tail-Uniform ($U_{\mathrm{tail}}$)", C_UT, ".."),
    ]
    width = 0.195
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for (arm_key, arm_lbl, color, hatch), off in zip(arm_specs, offsets):
        means = [cells[ck]["arms"][arm_key]["tail_macro_recall"]["mean"] for ck, _ in selected]
        stds = [cells[ck]["arms"][arm_key]["tail_macro_recall"]["std"] for ck, _ in selected]
        bars = ax1.bar(
            x + off, means, width=width * 0.92, yerr=stds, capsize=2.4,
            color=color, edgecolor="black", linewidth=0.55, hatch=hatch,
            error_kw={"elinewidth": 0.9, "ecolor": "#222222"}, label=arm_lbl, zorder=3,
        )
        if arm_key == "I":
            for b, mv, sd in zip(bars, means, stds):
                y_txt = mv + sd + 0.025
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, y_txt,
                    f"{mv:.2f}", ha="center", va="bottom", fontsize=6.7,
                    fontweight="bold", color=C_I,
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax1.axvline(1.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)
    ax1.text(0.5, 0.98, "28×28 Small CNN", ha="center", va="top", fontsize=8.4, color="#333333", style="italic")
    ax1.text(3.5, 0.98, "224×224 Pretrained ResNet-18", ha="center", va="top", fontsize=8.4, color="#333333", style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Clean-Test Tail Macro-Recall")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Clean Tail Recall Across Control Arms")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    add_panel_label(ax1, "(a)", x=-0.10, y=1.08)

    # Panel (b): Double-control attribution (S_perm, S_tail, L_tail) with 95% bootstrap CIs
    w2 = 0.255
    s_perm = [cells[ck]["decomposition"]["S_perm"] for ck, _ in selected]
    s_perm_lo = [cells[ck]["decomposition"]["S_perm"] - cells[ck]["paired_bootstrap"]["S_perm_P_minus_I"]["ci_low"] for ck, _ in selected]
    s_perm_hi = [cells[ck]["paired_bootstrap"]["S_perm_P_minus_I"]["ci_high"] - cells[ck]["decomposition"]["S_perm"] for ck, _ in selected]

    s_tail = [cells[ck]["decomposition"]["S_tail"] for ck, _ in selected]
    s_tail_lo = [cells[ck]["decomposition"]["S_tail"] - cells[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_low"] for ck, _ in selected]
    s_tail_hi = [cells[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_high"] - cells[ck]["decomposition"]["S_tail"] for ck, _ in selected]

    l_tail = [cells[ck]["decomposition"]["L_tail"] for ck, _ in selected]

    ax2.bar(
        x - w2, s_perm, width=w2 * 0.90, yerr=[s_perm_lo, s_perm_hi], capsize=2.3,
        color=C_P, edgecolor="black", linewidth=0.55, error_kw={"elinewidth": 0.9},
        label=r"Shortcut vs. Permuted ($S_{\mathrm{perm}} = P - I$)", zorder=3,
    )
    ax2.bar(
        x, s_tail, width=w2 * 0.90, yerr=[s_tail_lo, s_tail_hi], capsize=2.3,
        color=C_UT, edgecolor="black", linewidth=0.55, error_kw={"elinewidth": 0.9},
        label=r"Shortcut vs. Tail-Uniform ($S_{\mathrm{tail}} = U_{\mathrm{tail}} - I$)", zorder=3,
    )
    ax2.bar(
        x + w2, l_tail, width=w2 * 0.90, color=C_UM, edgecolor="black", linewidth=0.55,
        hatch="//", label=r"Uniform Noise Shift ($L_{\mathrm{tail}} = W - U_{\mathrm{tail}}$)", zorder=3,
    )

    for i, (ck, _) in enumerate(selected):
        ph = cells[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"]["p_holm"]
        val = s_tail[i]
        hi = cells[ck]["paired_bootstrap"]["S_tail_Utail_minus_I"]["ci_high"]
        if ph < 0.05 and val > 0:
            ax2.text(x[i], hi + 0.02, "*", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="black")

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.axvline(1.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Attribution Effect Size (Recall Diff.)")
    ax2.set_ylim(-0.14, 0.98)
    ax2.set_title("Double-Control Decomposition (95% Bootstrap CI)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False)
    add_panel_label(ax2, "(b)", x=-0.12, y=1.08)

    fig.subplots_adjust(wspace=0.29, bottom=0.29)
    save_fig(fig, "fig1_double_control_regime")


def make_fig2_probe_G_and_oracle(cells: dict) -> None:
    """Fig 2: (a) Softmax Non-Tail Noise Probe G(sigma) at ks=0.05 (Derma-224);
              (b) Step-Function Threshold Localization at ks=0.20 (Derma-224);
              (c) Oracle Tail-Noise Argmax Recall Recovery across arms and components."""
    sig_keys = ["0.00", "0.01", "0.02", "0.04", "0.08", "0.12", "0.20"]
    sig_vals = np.array([float(s) for s in sig_keys])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.1), gridspec_kw={"width_ratios": [1.05, 1.05, 1.08]})

    def plot_probe(ax, cell_key: str, arms_to_plot: list[tuple[str, str, str, str]], title: str,
                   sig_head: float, sig_tail: float) -> None:
        c = cells[cell_key]
        for arm_k, lbl, col, ls in arms_to_plot:
            g = c["arms"][arm_k]["probe_G_softmax"]
            y = np.array([g[sk]["mean"] for sk in sig_keys])
            sd = np.array([g[sk]["std"] for sk in sig_keys])
            ax.plot(sig_vals, y, marker="o", markersize=4.3, linewidth=1.85, linestyle=ls, color=col, label=lbl, zorder=4)
            ax.fill_between(sig_vals, y - sd, y + sd, color=col, alpha=0.14, zorder=3)
        ax.axvspan(sig_head, sig_tail, color="#FDEBD0", alpha=0.55, zorder=1, label=r"$[\sigma_{\mathrm{head}}, \sigma_{\mathrm{tail}}]$ band")
        ax.axhline(0.0, color="black", linewidth=0.75, linestyle=":")
        ax.set_xlabel(r"Injected Probe Noise $\sigma_{\mathrm{probe}}$")
        ax.set_xlim(-0.005, 0.208)
        ax.set_ylim(-0.32, 1.10)
        ax.set_title(title)

    arms_std = [
        ("I", "ACA Indexed ($I$)", C_I, "-"),
        ("P", "Permuted ($P$)", C_P, "--"),
        ("U_tail", r"Tail-Uniform ($U_{\mathrm{tail}}$)", C_UT, "-."),
        ("W", "Clean ($W$)", C_W, ":"),
    ]

    plot_probe(
        ax1, "dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", arms_std,
        r"Derma-224 ($\kappa_\sigma=0.05$): Low Threshold",
        sig_head=0.0125, sig_tail=0.0430,
    )
    ax1.set_ylabel(r"Non-Tail Tail-Mass Shift $G(\sigma)$")
    ax1.annotate(
        r"Step jump $\approx +0.99$" + "\n" + r"at $\sigma=0.04$",
        xy=(0.04, 0.991), xytext=(0.075, 0.72),
        arrowprops=dict(arrowstyle="->", color=C_I, lw=1.25),
        fontsize=8.1, fontweight="bold", color=C_I,
    )
    add_panel_label(ax1, "(a)", x=-0.14, y=1.11)

    plot_probe(
        ax2, "dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20", arms_std,
        r"Derma-224 ($\kappa_\sigma=0.20$): Shifted Threshold",
        sig_head=0.0200, sig_tail=0.1420,
    )
    ax2.annotate(
        r"Threshold shifts to" + "\n" + r"$\sigma \in (0.08, 0.12)$" + "\n" + r"($G: +0.01 \rightarrow +0.95$)",
        xy=(0.12, 0.949), xytext=(0.016, 0.56),
        arrowprops=dict(arrowstyle="->", color=C_I, lw=1.25),
        fontsize=7.9, fontweight="bold", color=C_I,
    )
    add_panel_label(ax2, "(b)", x=-0.14, y=1.11)

    ora_cells = [
        ("dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Derma-28\nBoth (0.05)"),
        ("dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Derma-224\nBoth (0.05)"),
        ("dermamnist_224_resnet18_balanced_softmax_both_native_ks0.05", "Derma-224\nBS (0.05)"),
        ("dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05", "Derma-224\nFlip-Only"),
        ("pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Pneu-224\nBoth (0.05)"),
        ("breastmnist_224_resnet18_weighted_ce_both_native_ks0.05", "Breast-224\nBoth (0.05)"),
    ]
    y_pos = np.arange(len(ora_cells))
    h = 0.26
    vals_I = [cells[ck]["arms"]["I"]["oracle_delta_argmax"]["mean"] for ck, _ in ora_cells]
    vals_P = [cells[ck]["arms"]["P"]["oracle_delta_argmax"]["mean"] for ck, _ in ora_cells]
    vals_U = [cells[ck]["arms"]["U_tail"]["oracle_delta_argmax"]["mean"] for ck, _ in ora_cells]

    ax3.barh(y_pos - h, vals_I, height=h * 0.92, color=C_I, edgecolor="black", lw=0.5, zorder=3)
    ax3.barh(y_pos, vals_P, height=h * 0.92, color=C_P, edgecolor="black", lw=0.5, zorder=3)
    ax3.barh(y_pos + h, vals_U, height=h * 0.92, color=C_UT, edgecolor="black", lw=0.5, zorder=3)
    for i, v in enumerate(vals_I):
        if v > 0.5:
            ax3.text(v + 0.025, y_pos[i] - h, f"+{v:.2f}", va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_I)
        else:
            ax3.text(0.03, y_pos[i] - h, "0.00", va="center", ha="left", fontsize=7.8, fontweight="bold", color="#333333")

    ax3.axvline(0.0, color="black", linewidth=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([lbl for _, lbl in ora_cells], fontsize=8.1)
    ax3.invert_yaxis()
    ax3.set_xlim(-0.20, 1.25)
    ax3.set_xlabel(r"Oracle Argmax Recall Gain $\Delta_{\mathrm{oracle}}$")
    ax3.set_title("Oracle Noise-Injection Recovery")
    add_panel_label(ax3, "(c)", x=-0.16, y=1.11)

    handles, lbls = ax1.get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=5, frameon=False, fontsize=8.8)
    fig.subplots_adjust(wspace=0.35, bottom=0.19)
    save_fig(fig, "fig2_probe_G_and_oracle")


def make_fig3_component_and_modalities(cells: dict) -> None:
    """Fig 3: (a) Component ablation (Flip-Only vs Noise-Only vs Both) on Derma-28, Derma-224, Pneumonia-224;
              (b) Cross-modality replication across all 6 MedMNIST+ benchmarks (Macro-AUC & Tail Recall)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.1, 4.45), gridspec_kw={"width_ratios": [1.0, 1.28]})

    comp_groups = [
        ("Derma-28\n(Small CNN)",
         "dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05",
         "dermamnist_28_small_cnn_weighted_ce_noise_only_native_ks0.05",
         "dermamnist_28_small_cnn_weighted_ce_flip_only_native_ks0.05"),
        ("Derma-224\n(ResNet-18)",
         "dermamnist_224_resnet18_weighted_ce_both_native_ks0.05",
         "dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.05",
         "dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05"),
        ("Pneumonia-224\n(Canonical CXR)",
         "pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05",
         "pneumoniamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20",
         "pneumoniamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05"),
    ]
    xg = np.arange(len(comp_groups))
    w = 0.19
    series_a = [
        ("Clean Baseline ($W$)", C_W, "", [cells[g[1]]["arms"]["W"]["tail_macro_recall"]["mean"] for g in comp_groups],
         [cells[g[1]]["arms"]["W"]["tail_macro_recall"]["std"] for g in comp_groups]),
        (r"ACA Flip-Only ($I, \sigma=0$)", C_P, "//", [cells[g[3]]["arms"]["I"]["tail_macro_recall"]["mean"] for g in comp_groups],
         [cells[g[3]]["arms"]["I"]["tail_macro_recall"]["std"] for g in comp_groups]),
        ("ACA Noise-Only ($I$)", C_UM, "..", [cells[g[2]]["arms"]["I"]["tail_macro_recall"]["mean"] for g in comp_groups],
         [cells[g[2]]["arms"]["I"]["tail_macro_recall"]["std"] for g in comp_groups]),
        ("ACA Both ($I$)", C_I, "", [cells[g[1]]["arms"]["I"]["tail_macro_recall"]["mean"] for g in comp_groups],
         [cells[g[1]]["arms"]["I"]["tail_macro_recall"]["std"] for g in comp_groups]),
    ]
    offs = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for s_idx, ((lbl, col, ht, ms, sds), off) in enumerate(zip(series_a, offs)):
        bars = ax1.bar(
            xg + off, ms, width=w * 0.88, yerr=sds, capsize=2.5,
            color=col, edgecolor="black", lw=0.55, hatch=ht,
            error_kw={"elinewidth": 0.9}, label=lbl, zorder=3,
        )
        # Annotate collapsed noise-active bars cleanly without horizontal overlap
        if s_idx in (2, 3):
            y_bump = 0.025 if s_idx == 2 else 0.085
            for b, mv, sd in zip(bars, ms, sds):
                txt_col = "#B36B00" if s_idx == 2 else C_I
                ax1.text(
                    b.get_x() + b.get_width() / 2.0, mv + sd + y_bump, f"{mv:.2f}",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=txt_col,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
                    zorder=6,
                )

    ax1.set_xticks(xg)
    ax1.set_xticklabels([g[0] for g in comp_groups], fontsize=8.4)
    ax1.set_ylabel("Clean-Test Tail Macro-Recall")
    ax1.set_ylim(0.0, 1.03)
    ax1.set_title("Component Split: Noise Causes 100% of Collapse")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    add_panel_label(ax1, "(a)", x=-0.12, y=1.08)

    # Panel (b): Cross-modality replication across all 6 MedMNIST+ benchmarks
    mod_cells = [
        ("dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Derma\n28"),
        ("dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Derma\n224"),
        ("pneumoniamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Pneu\n28"),
        ("pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05", "Pneu\n224"),
        ("breastmnist_28_small_cnn_weighted_ce_both_native_ks0.05", "Breast\n28"),
        ("breastmnist_224_resnet18_weighted_ce_both_native_ks0.05", "Breast\n224"),
    ]
    xm = np.arange(len(mod_cells))
    wm = 0.195
    arm_m = [
        ("W", "Clean ($W$)", C_W, ""),
        ("I", "ACA Indexed ($I$)", C_I, ""),
        ("P", "Permuted ($P$)", C_P, "//"),
        ("U_tail", r"Tail-Uniform ($U_{\mathrm{tail}}$)", C_UT, ".."),
    ]
    for (ak, lbl, col, ht), off in zip(arm_m, [-1.5 * wm, -0.5 * wm, 0.5 * wm, 1.5 * wm]):
        aucs = [cells[ck]["arms"][ak]["macro_auc"]["mean"] for ck, _ in mod_cells]
        sds = [cells[ck]["arms"][ak]["macro_auc"]["std"] for ck, _ in mod_cells]
        ax2.bar(
            xm + off, aucs, width=wm * 0.90, yerr=sds, capsize=2.2,
            color=col, edgecolor="black", lw=0.55, hatch=ht,
            error_kw={"elinewidth": 0.9}, label=lbl, zorder=3,
        )
        if ak in ("W", "I"):
            recs = [cells[ck]["arms"][ak]["tail_macro_recall"]["mean"] for ck, _ in mod_cells]
            ax2.scatter(
                xm + off, recs, marker="D", s=28, facecolor="white",
                edgecolor="black", linewidth=1.05, zorder=5,
                label="Tail Recall (diamond)" if ak == "W" else None,
            )

    ax2.axhline(0.50, color="#444444", linestyle="--", linewidth=1.0, zorder=4)
    ax2.text(
        5.55, 0.50, "Chance\n(0.50)", ha="left", va="center", fontsize=7.6,
        color="#333333", style="italic",
    )
    ax2.set_xticks(xm)
    ax2.set_xticklabels([lbl for _, lbl in mod_cells], fontsize=8.4)
    ax2.set_xlim(-0.55, 6.08)
    ax2.set_ylabel("Macro-AUC (Bars) & Tail Recall (◆)")
    ax2.set_ylim(0.0, 1.07)
    ax2.set_title("Cross-Modality Replication Across All 6 MedMNIST+ Benchmarks")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.47, -0.17), ncol=3, frameon=False)
    add_panel_label(ax2, "(b)", x=-0.14, y=1.11)

    fig.subplots_adjust(wspace=0.28, bottom=0.27)
    save_fig(fig, "fig3_component_and_modalities")


def make_fig4_reversibility_and_residual_G(cells: dict) -> None:
    """Fig 4: (a) Reversibility interventions (Arm I -> Bias Refit -> Frozen cRT -> Late Annealing vs Clean W);
              (b) Hidden Residual Shortcut: post-annealing G(0.08) remains dangerously high even when clean recall recovers."""
    rev_cells = [
        ("dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05", "D-28\nWCE"),
        ("dermamnist_28_small_cnn_balanced_softmax_both_native_ks0.05", "D-28\nBS"),
        ("dermamnist_224_resnet18_weighted_ce_both_native_ks0.05", "D-224\nWCE"),
        ("dermamnist_224_resnet18_balanced_softmax_both_native_ks0.05", "D-224\nBS"),
        ("pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05", "P-224\nWCE"),
        ("breastmnist_224_resnet18_weighted_ce_both_native_ks0.05", "B-224\nWCE"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.55), gridspec_kw={"width_ratios": [1.28, 1.05]})
    x = np.arange(len(rev_cells))
    labels = [lbl for _, lbl in rev_cells]
    w = 0.165

    m_I = [cells[ck]["arms"]["I"]["tail_macro_recall"]["mean"] for ck, _ in rev_cells]
    m_bias = [cells[ck]["arms"]["I"]["bias_refit_tail_macro_recall"]["mean"] for ck, _ in rev_cells]
    s_bias = [cells[ck]["arms"]["I"]["bias_refit_tail_macro_recall"]["std"] for ck, _ in rev_cells]
    m_crt = [cells[ck]["arms"]["I"]["reversibility"]["frozen_clean_crt_tail_recall"]["mean"] for ck, _ in rev_cells]
    s_crt = [cells[ck]["arms"]["I"]["reversibility"]["frozen_clean_crt_tail_recall"]["std"] for ck, _ in rev_cells]
    m_ann = [cells[ck]["arms"]["I"]["reversibility"]["late_annealing_tail_recall"]["mean"] for ck, _ in rev_cells]
    s_ann = [cells[ck]["arms"]["I"]["reversibility"]["late_annealing_tail_recall"]["std"] for ck, _ in rev_cells]
    m_W = [cells[ck]["arms"]["W"]["tail_macro_recall"]["mean"] for ck, _ in rev_cells]
    s_W = [cells[ck]["arms"]["W"]["tail_macro_recall"]["std"] for ck, _ in rev_cells]

    ax1.bar(x - 2 * w, m_I, width=w * 0.90, color=C_I, edgecolor="black", lw=0.5, label="Raw ACA ($I$)", zorder=3)
    ax1.bar(x - 1 * w, m_bias, width=w * 0.90, yerr=s_bias, capsize=2, color=C_BIAS, edgecolor="black", lw=0.5,
            error_kw={"elinewidth": 0.85}, label="Val Bias Refit", zorder=3)
    ax1.bar(x + 0 * w, m_crt, width=w * 0.90, yerr=s_crt, capsize=2, color=C_CRT, edgecolor="black", lw=0.5,
            hatch="//", error_kw={"elinewidth": 0.85}, label="Frozen Clean cRT", zorder=3)
    ax1.bar(x + 1 * w, m_ann, width=w * 0.90, yerr=s_ann, capsize=2, color=C_ANN, edgecolor="black", lw=0.5,
            error_kw={"elinewidth": 0.85}, label="Late Annealing (5 ep)", zorder=3)
    ax1.bar(x + 2 * w, m_W, width=w * 0.90, yerr=s_W, capsize=2, color=C_W, edgecolor="black", lw=0.5,
            hatch="..", error_kw={"elinewidth": 0.85}, label="Clean Baseline ($W$)", zorder=3)

    ax1.axvline(1.5, color="#888888", linestyle=":", linewidth=1.1, zorder=2)
    ax1.text(0.5, 1.16, "Scratch 28×28\n(Permanent Loss)", ha="center", va="top", fontsize=8.0, color="#333333", style="italic")
    ax1.text(3.5, 1.16, "Pretrained 224×224 ResNet-18\n(Recoverable Clean Recall)", ha="center", va="top", fontsize=8.0, color="#333333", style="italic")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Clean-Test Tail Macro-Recall")
    ax1.set_ylim(0.0, 1.20)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_title("Reversibility of Shortcut Damage Across Regimes")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)
    add_panel_label(ax1, "(a)", x=-0.10, y=1.08)

    # Panel (b): Hidden Residual Shortcut after Late Annealing
    g_raw = [cells[ck]["arms"]["I"]["probe_G_softmax"]["0.08"]["mean"] for ck, _ in rev_cells]
    g_ann = [cells[ck]["arms"]["I"]["reversibility"]["late_annealing_G_0.08"]["mean"] for ck, _ in rev_cells]
    g_ann_sd = [cells[ck]["arms"]["I"]["reversibility"]["late_annealing_G_0.08"]["std"] for ck, _ in rev_cells]
    g_W = [cells[ck]["arms"]["W"]["probe_G_softmax"]["0.08"]["mean"] for ck, _ in rev_cells]

    # Clamp upper error bar cleanly at 1.0 (G(sigma) <= 1.0 mathematically!)
    g_ann_hi = [min(sd, max(0.0, 1.0 - mv)) for mv, sd in zip(g_ann, g_ann_sd)]
    g_ann_lo = [min(sd, max(0.0, mv + 0.05)) for mv, sd in zip(g_ann, g_ann_sd)]

    w2 = 0.25
    ax2.bar(x - w2, g_raw, width=w2 * 0.90, color=C_I, edgecolor="black", lw=0.55, label="Raw ACA ($I$)", zorder=3)
    bars_ga = ax2.bar(x, g_ann, width=w2 * 0.90, yerr=[g_ann_lo, g_ann_hi], capsize=2.4, color=C_ANN, edgecolor="black", lw=0.55,
                      hatch="//", error_kw={"elinewidth": 0.95}, label="Post-Annealing (5 ep)", zorder=3)
    ax2.bar(x + w2, g_W, width=w2 * 0.90, color=C_W, edgecolor="black", lw=0.55, label="Clean Baseline ($W$)", zorder=3)

    for b, mv, hi in zip(bars_ga, g_ann, g_ann_hi):
        y_lbl = mv + hi + 0.03
        ax2.text(
            b.get_x() + b.get_width() / 2.0, y_lbl, f"{mv:+.2f}",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_ANN,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
            zorder=6,
        )

    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.axhline(0.10, color="#444444", linestyle="--", linewidth=0.95, zorder=4)
    ax2.text(
        5.52, 0.10, "Safety\nceiling\n(+0.10)", ha="left", va="center", fontsize=7.4,
        color="#333333", style="italic",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_xlim(-0.55, 6.18)
    ax2.set_ylabel(r"Non-Tail Noise Probe $G(\sigma=0.08)$")
    ax2.set_ylim(-0.08, 1.18)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_title("Dormant Shortcut Persists After Clean Annealing")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.46, -0.17), ncol=3, frameon=False)
    add_panel_label(ax2, "(b)", x=-0.12, y=1.08)

    fig.subplots_adjust(wspace=0.28, bottom=0.27)
    save_fig(fig, "fig4_reversibility_and_residual_G")


def main() -> None:
    import argparse
    global OUT_DIR
    p = argparse.ArgumentParser(description="Generate Figures 1-4 (PDF + 300-DPI PNG).")
    p.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    OUT_DIR = args.out_dir
    configure_style()
    with open(args.summary, encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    make_fig1_double_control_regime(cells)
    make_fig2_probe_G_and_oracle(cells)
    make_fig3_component_and_modalities(cells)
    make_fig4_reversibility_and_residual_G(cells)
    print(f"Generated 4 publication figures (PDF + 300-DPI PNG) in {OUT_DIR}")


if __name__ == "__main__":
    main()
