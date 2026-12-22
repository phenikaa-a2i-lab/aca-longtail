"""Aggregate per-seed benchmark JSONs with 2,000-resample paired bootstrap CIs and Holm-Bonferroni p-values."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.aca_data import DATASET_SPECS, DEFAULT_MEDMNIST_ROOT, load_medmnist_arrays
from src.aca_probes import compute_double_control_decomposition


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 5) for x in adj]


def paired_bootstrap_tail_recall(
    preds_a_list: list[np.ndarray],
    preds_b_list: list[np.ndarray],
    labels: np.ndarray,
    tail_classes: tuple[int, ...],
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    n = len(labels)
    rng = np.random.default_rng(seed)
    tail_idx = list(tail_classes)

    def _macro_tail(preds_list: list[np.ndarray], sample_idx: np.ndarray) -> float:
        y_s = labels[sample_idx]
        seed_vals = []
        for pr in preds_list:
            p_s = pr[sample_idx]
            recs = [float(np.mean(p_s[y_s == c] == c)) for c in tail_idx if np.any(y_s == c)]
            if recs:
                seed_vals.append(float(np.mean(recs)))
        return float(np.mean(seed_vals)) if seed_vals else 0.0

    obs = _macro_tail(preds_a_list, np.arange(n)) - _macro_tail(preds_b_list, np.arange(n))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = _macro_tail(preds_a_list, idx) - _macro_tail(preds_b_list, idx)

    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "diff": round(obs, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "p_two_sided": round(max(p_two, 1.0 / (n_boot + 1)), 5),
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 5),
        "n": int(len(arr)),
    }


def aggregate_all(results_dir: Path, data_root: Path) -> dict[str, Any]:
    cells: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(results_dir.glob("*/*.json")):
        if p.parent.name == "summary":
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        if "meta" not in data:
            continue
        cells[p.parent.name][data["meta"]["arm"]].append(data)

    w_registry: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for arms in cells.values():
        if "W" in arms and arms["W"]:
            m = arms["W"][0]["meta"]
            key = (m["dataset"], m["size"], m["arch"], m["loss"], m["target_rho"])
            if key not in w_registry or len(arms["W"]) > len(w_registry[key]):
                w_registry[key] = arms["W"]

    for arms in cells.values():
        if "W" not in arms:
            m = next(iter(arms.values()))[0]["meta"]
            key = (m["dataset"], m["size"], m["arch"], m["loss"], m["target_rho"])
            if key in w_registry:
                arms["W"] = w_registry[key]

    label_cache: dict[tuple[str, int], np.ndarray] = {}
    summary: dict[str, Any] = {"cells": {}}
    pvals_to_adjust: list[tuple[str, str, float]] = []

    for cell_name in sorted(cells.keys()):
        arms = cells[cell_name]
        ref_meta = next(iter(arms.values()))[0]["meta"]
        ds_name, sz = ref_meta["dataset"], int(ref_meta["size"])
        tail_classes = tuple(DATASET_SPECS[ds_name]["tail_classes"])
        if (ds_name, sz) not in label_cache:
            label_cache[(ds_name, sz)] = load_medmnist_arrays(ds_name, sz, root=data_root)["test_labels"]
        y_test = label_cache[(ds_name, sz)]

        arm_stats: dict[str, Any] = {}
        for arm_name, runs in sorted(arms.items()):
            runs_sorted = sorted(runs, key=lambda r: r["meta"]["seed"])
            probe_keys = sorted(runs_sorted[0]["probe_G_softmax"].keys(), key=float)
            arm_entry: dict[str, Any] = {
                "tail_macro_recall": _mean_std([r["clean_test"]["tail_macro_recall"] for r in runs_sorted]),
                "tail_pooled_recall": _mean_std([r["clean_test"]["tail_pooled_recall"] for r in runs_sorted]),
                "macro_f1": _mean_std([r["clean_test"]["macro_f1"] for r in runs_sorted]),
                "macro_auc": _mean_std([r["clean_test"]["macro_auc"] for r in runs_sorted]),
                "tail_auc": _mean_std([r["clean_test"]["tail_auc"] for r in runs_sorted]),
                "tail_memorization_gap": _mean_std([r["tail_memorization_gap"] for r in runs_sorted]),
                "mi_sigma_mean": _mean_std([r["meta"]["mi_sigma_mean"] for r in runs_sorted]),
                "mi_flip_mean": _mean_std([r["meta"]["mi_flip_mean"] for r in runs_sorted]),
                "oracle_delta_argmax": _mean_std(
                    [r["oracle_tail_noise_probe"]["oracle_delta_argmax_recall"] for r in runs_sorted]
                ),
                "bias_refit_tail_macro_recall": _mean_std(
                    [r["posthoc_bias_refit"]["tail_macro_recall"] for r in runs_sorted]
                ),
                "probe_G_softmax": {
                    k: _mean_std([r["probe_G_softmax"][k] for r in runs_sorted]) for k in probe_keys
                },
            }
            if arm_name == "I" and runs_sorted[0].get("reversibility"):
                rev_runs = [r["reversibility"] for r in runs_sorted if r.get("reversibility")]
                if rev_runs:
                    arm_entry["reversibility"] = {
                        "frozen_clean_crt_tail_recall": _mean_std(
                            [rv["frozen_clean_crt"]["tail_macro_recall"] for rv in rev_runs]
                        ),
                        "late_annealing_tail_recall": _mean_std(
                            [rv["late_annealing"]["tail_macro_recall"] for rv in rev_runs]
                        ),
                        "late_annealing_G_0.08": _mean_std(
                            [rv["late_annealing_probe_G"]["0.08"] for rv in rev_runs]
                        ),
                    }
            arm_stats[arm_name] = arm_entry

        decomp: dict[str, Any] = {}
        bootstrap: dict[str, Any] = {}
        if all(a in arms for a in ("W", "I", "P", "U_tail")):
            common_seeds = sorted(
                set(r["meta"]["seed"] for r in arms["W"])
                & set(r["meta"]["seed"] for r in arms["I"])
                & set(r["meta"]["seed"] for r in arms["P"])
                & set(r["meta"]["seed"] for r in arms["U_tail"])
            )
            by_arm_seed = {
                a: {r["meta"]["seed"]: np.asarray(r["test_preds"], dtype=np.int64) for r in arms[a]}
                for a in ("W", "I", "P", "U_tail")
            }
            if common_seeds:
                pr_W = [by_arm_seed["W"][s] for s in common_seeds]
                pr_I = [by_arm_seed["I"][s] for s in common_seeds]
                pr_P = [by_arm_seed["P"][s] for s in common_seeds]
                pr_Ut = [by_arm_seed["U_tail"][s] for s in common_seeds]
                bs_T = paired_bootstrap_tail_recall(pr_W, pr_I, y_test, tail_classes)
                bs_Sp = paired_bootstrap_tail_recall(pr_P, pr_I, y_test, tail_classes)
                bs_St = paired_bootstrap_tail_recall(pr_Ut, pr_I, y_test, tail_classes)
                bootstrap = {"T_W_minus_I": bs_T, "S_perm_P_minus_I": bs_Sp, "S_tail_Utail_minus_I": bs_St}
                pvals_to_adjust.extend([
                    (cell_name, "T_W_minus_I", bs_T["p_two_sided"]),
                    (cell_name, "S_perm_P_minus_I", bs_Sp["p_two_sided"]),
                    (cell_name, "S_tail_Utail_minus_I", bs_St["p_two_sided"]),
                ])
                decomp = compute_double_control_decomposition(
                    m_W=arm_stats["W"]["tail_macro_recall"]["mean"],
                    m_I=arm_stats["I"]["tail_macro_recall"]["mean"],
                    m_P=arm_stats["P"]["tail_macro_recall"]["mean"],
                    m_Utail=arm_stats["U_tail"]["tail_macro_recall"]["mean"],
                    ci_T=(bs_T["ci_low"], bs_T["ci_high"]),
                )

        summary["cells"][cell_name] = {
            "meta": {k: ref_meta[k] for k in ("dataset", "size", "arch", "loss", "component", "target_rho", "kappa_sigma")},
            "policy": next(iter(arms.values()))[0]["policy"],
            "arms": arm_stats,
            "decomposition": decomp,
            "paired_bootstrap": bootstrap,
        }

    for key_name in ("T_W_minus_I", "S_perm_P_minus_I", "S_tail_Utail_minus_I"):
        subset = [(cn, p) for cn, kn, p in pvals_to_adjust if kn == key_name]
        adj = holm_bonferroni([p for _, p in subset])
        for (cn, _), p_adj in zip(subset, adj):
            summary["cells"][cn]["paired_bootstrap"][key_name]["p_holm"] = p_adj

    (results_dir / "summary_tables.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def write_markdown_report(summary: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Real MedMNIST+ Double-Control Causal Attribution Summary",
        "",
        "| Cell | m(W) | m(I) | m(P) | m(U_tail) | T=W-I | S_perm | S_tail | L_tail | G_I(0.08) | G_P(0.08) | Oracle ΔI | p_Holm(S_tail) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cn, c in summary["cells"].items():
        dec = c.get("decomposition") or {}
        bs = c.get("paired_bootstrap") or {}
        if not dec:
            continue
        arms = c["arms"]
        lines.append(
            f"| `{cn}` | {arms['W']['tail_macro_recall']['mean']:.3f} | "
            f"{arms['I']['tail_macro_recall']['mean']:.3f} | "
            f"{arms['P']['tail_macro_recall']['mean']:.3f} | "
            f"{arms['U_tail']['tail_macro_recall']['mean']:.3f} | "
            f"{dec['T']:+.3f} | {dec['S_perm']:+.3f} | {dec['S_tail']:+.3f} | {dec['L_tail']:+.3f} | "
            f"{arms['I']['probe_G_softmax'].get('0.08', {}).get('mean', 0.0):+.3f} | "
            f"{arms['P']['probe_G_softmax'].get('0.08', {}).get('mean', 0.0):+.3f} | "
            f"{arms['I']['oracle_delta_argmax']['mean']:+.3f} | "
            f"{bs.get('S_tail_Utail_minus_I', {}).get('p_holm', 1.0):.4f} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate MedMNIST+ double-control results.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results_repro")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MEDMNIST_ROOT)
    args = parser.parse_args()

    summary = aggregate_all(args.results_dir, args.data_root)
    write_markdown_report(summary, args.results_dir / "summary_report.md")
    print(f"Aggregated {len(summary['cells'])} cells -> {args.results_dir / 'summary_report.md'}")


if __name__ == "__main__":
    main()
