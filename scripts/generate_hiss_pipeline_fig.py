"""Generate Figure 1 for HISS: End-to-End Clinical CAD Shortcut Audit, Remediation & Certification Pipeline.

Produces a crisp vector PDF + 300-DPI PNG schematic in `paper_hiss/figures/fig1_hiss_pipeline.{pdf,png}`.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/paper_hiss/figures")


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: list[str],
    header_color: str,
    fill_color: str,
    edge_color: str,
    badge: str = "",
) -> None:
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.020",
        facecolor=fill_color, edgecolor=edge_color, linewidth=1.4, zorder=2,
    )
    ax.add_patch(card)

    hh = 0.135
    header = FancyBboxPatch(
        (x, y + h - hh), w, hh,
        boxstyle="round,pad=0.010,rounding_size=0.020",
        facecolor=header_color, edgecolor=edge_color, linewidth=1.1, zorder=3,
    )
    ax.add_patch(header)

    if badge:
        ax.text(
            x + 0.012, y + h - hh * 0.5, badge,
            fontsize=8.2, fontweight="bold", color="#FFFDF5",
            va="center", ha="left", zorder=4,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#1F2937", edgecolor="none", alpha=0.35),
        )
        ax.text(
            x + 0.044, y + h - hh * 0.5, title,
            fontsize=8.8, fontweight="bold", color="white",
            va="center", ha="left", zorder=4,
        )
    else:
        ax.text(
            x + w / 2.0, y + h - hh * 0.5, title,
            fontsize=8.8, fontweight="bold", color="white",
            va="center", ha="center", zorder=4,
        )

    y_top = y + h - hh - 0.040
    step = (h - hh - 0.055) / max(len(body_lines), 1)
    for idx, line in enumerate(body_lines):
        is_emph = line.startswith("*")
        txt = line.lstrip("*")
        ax.text(
            x + 0.013, y_top - idx * step, txt,
            fontsize=7.7 if not is_emph else 7.8,
            fontweight="bold" if is_emph else "normal",
            color="#111827" if not is_emph else edge_color,
            va="top", ha="left", zorder=4,
        )


def draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#374151",
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
    ha: str = "center",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6.2,head_width=3.6",
        color=color, linewidth=1.65, zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = lx if lx is not None else (x1 + x2) / 2.0
        my = ly if ly is not None else (y1 + y2) / 2.0 + 0.035
        ax.text(
            mx, my, label, fontsize=7.5, fontweight="bold", color=color,
            ha=ha, va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.92),
        )


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(13.4, 5.3), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5, 0.968,
        "Pre-Deployment Clinical CAD Shortcut Audit, Remediation, and Safety Certification Pipeline",
        fontsize=11.5, fontweight="bold", color="#111827", ha="center", va="top",
    )
    ax.text(
        0.5, 0.918,
        "Aligned with CLAIM 2024 & TRIPOD+AI  |  378 primary + 57 control base runs (CNNs, ResNet-50, ViT-B/16; 3 modalities)",
        fontsize=8.2, color="#4B5563", ha="center", va="top",
    )

    y_top = 0.37
    h_top = 0.48
    w_box = 0.205
    xs = [0.016, 0.270, 0.524, 0.778]

    draw_box(
        ax, xs[0], y_top, w_box, h_top,
        title="Policy & MI Audit",
        badge="1",
        header_color="#2B5B84", fill_color="#F4F8FB", edge_color="#2B5B84",
        body_lines=[
            "Inspect class-indexed policy:",
            " • Flips, Gaussian, Speckle-like,",
            "   Poisson-like, Photometric jitter",
            r"Compute $I(Y;\theta)$ in nats:",
            r"*Gate: $I(Y;\theta_{\mathrm{noise}}) = 0$",
            "Flag if class rarity drives",
            "pixel-level noise/intensity.",
        ],
    )

    draw_box(
        ax, xs[1], y_top, w_box, h_top,
        title="Double-Control Split",
        badge="2",
        header_color="#B45309", fill_color="#FFFBF2", edge_color="#B45309",
        body_lines=[
            "Run matched control arms:",
            " • Clean baseline ($W$)",
            " • Indexed ACA treatment ($I$)",
            " • Permuted control ($P$)",
            r" • Tail-uniform ($U_{\mathrm{tail}}$)",
            r"*Decompose: $T = L + S$",
            "2,000 paired bootstrap CIs.",
        ],
    )

    draw_box(
        ax, xs[2], y_top, w_box, h_top,
        title="Off-Manifold Probe",
        badge="3",
        header_color="#C2410C", fill_color="#FFF6F3", edge_color="#C2410C",
        body_lines=[
            r"Clean test ($\sigma=0$) misses",
            "dormant post-anneal traps!",
            r"Non-tail probe $G(\sigma)$:",
            r" $\mathbb{E}[p_{\mathrm{tail}}(x+\sigma\varepsilon)-p_{\mathrm{tail}}(x)]$",
            "Audit ECE, Brier, Sens@90%Sp",
            r"*Fail if $\max |G(\sigma)| > 0.10$",
            "Catches silent max|G| = 0.66–1.00.",
        ],
    )

    draw_box(
        ax, xs[3], y_top, w_box, h_top,
        title="NCA Remediate & Certify",
        badge="4",
        header_color="#047857", fill_color="#F2FBF7", edge_color="#047857",
        body_lines=[
            "5–10 ep Noise-Consistency",
            "Clean Annealing (NCA):",
            r" $\mathcal{L}_{\mathrm{NCA}} = \frac{1}{2}\mathcal{L}(x)+\frac{1}{2}\mathcal{L}(\tilde{x})$",
            r"   $+\lambda\,D_{\mathrm{KL}}(\mathrm{sg}(p)\,\|\,\tilde{p})$",
            r" Label-free $\sigma\sim\mathcal{U}(0,\sigma_{\max})$",
            r"*Certify: Recall $\approx W$ AND",
            r"*$\max |G(\sigma)| \leq 0.10$ (PASS).",
        ],
    )

    mid_y = y_top + h_top * 0.48
    draw_arrow(ax, xs[0] + w_box + 0.012, mid_y, xs[1] - 0.012, mid_y, color="#2B5B84")
    draw_arrow(ax, xs[1] + w_box + 0.012, mid_y, xs[2] - 0.012, mid_y, color="#B45309")
    draw_arrow(
        ax, xs[2] + w_box + 0.012, mid_y, xs[3] - 0.012, mid_y,
        color="#C2410C", label="Fail", lx=(xs[2] + w_box + xs[3]) / 2.0, ly=mid_y + 0.045,
    )

    # Bottom row
    y_bot = 0.045
    h_bot = 0.215

    trap = FancyBboxPatch(
        (0.016, y_bot), 0.460, h_bot,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.35, linestyle="--", zorder=2,
    )
    ax.add_patch(trap)
    ax.text(
        0.032, y_bot + h_bot - 0.026,
        "UNSAFE PATH: Standard Clean Fine-Tuning / Late Annealing Alone",
        fontsize=8.2, fontweight="bold", color="#991B1B", va="top", ha="left", zorder=4,
    )
    ax.text(
        0.032, y_bot + h_bot - 0.080,
        "• Clean recall recovers on σ=0 test sets (e.g., 0.778 vs 0.738 on Derma-224),\n"
        "  creating a false sense of safety under standard hospital validation.\n"
        "• Dormant pixel-variance filters persist: max|G| = 0.66–1.00 (FAILS gate).",
        fontsize=7.6, color="#374151", va="top", ha="left", linespacing=1.38, zorder=4,
    )

    safe = FancyBboxPatch(
        (0.524, y_bot), 0.460, h_bot,
        boxstyle="round,pad=0.010,rounding_size=0.018",
        facecolor="#ECFDF5", edgecolor="#059669", linewidth=1.45, zorder=2,
    )
    ax.add_patch(safe)
    ax.text(
        0.540, y_bot + h_bot - 0.026,
        "CERTIFIED DEPLOYMENT: Label-Free Policy or NCA-Remediated Model",
        fontsize=8.2, fontweight="bold", color="#065F46", va="top", ha="left", zorder=4,
    )
    ax.text(
        0.540, y_bot + h_bot - 0.080,
        "• Suppresses Gaussian, speckle-like, and Poisson-like shortcuts across CNNs & ViT.\n"
        "• Restores minority-class recall, calibration (ECE), and Sens@90%Spec while\n"
        "  enforcing max |G(σ)| ≤ 0.10 across the calibrated acquisition-noise band (PASS).",
        fontsize=7.6, color="#374151", va="top", ha="left", linespacing=1.38, zorder=4,
    )

    draw_arrow(
        ax, xs[2] + 0.045, y_top - 0.012, 0.435, y_bot + h_bot + 0.012,
        color="#DC2626", label="No KL Reg.", lx=0.455, ly=0.315, ha="right",
    )
    draw_arrow(
        ax, xs[3] + w_box * 0.5, y_top - 0.012, xs[3] + w_box * 0.5, y_bot + h_bot + 0.012,
        color="#059669", label="Re-Audit PASS", lx=xs[3] + w_box * 0.5 + 0.012, ly=0.315, ha="left",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig1_hiss_pipeline.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(OUT_DIR / "fig1_hiss_pipeline.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved polished {OUT_DIR / 'fig1_hiss_pipeline.pdf'} and .png")


if __name__ == "__main__":
    main()
