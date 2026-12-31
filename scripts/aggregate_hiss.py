"""Aggregate HISS extension experiments (Exp A: NCA Cure & Calibration,
Exp B: ViT-B/16 & ResNet-50 Generality, Exp C: Clinical Physics/Photometric Perturbations)
with paired bootstrap 95% CIs and Holm-Bonferroni correction.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from aca_data import DATASET_SPECS, load_medmnist_arrays
from aca_probes import compute_double_control_decomposition
from aggregate_and_plot import holm_bonferroni, paired_bootstrap_tail_recall

HISS_RESULTS_DIR = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss")


def _ms(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 5),
        "n": int(len(arr)),
    }


def aggregate_hiss(results_dir: Path = HISS_RESULTS_DIR) -> dict[str, Any]:
    cells: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for p in sorted(results_dir.glob("*/*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "meta" not in data:
            continue
        cells[p.parent.name][data["meta"]["arm"]].append(data)

    # Share Clean W from Exp A into Exp C cells on identical (dataset, size, arch, loss)
    w_map: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for cname, arms in cells.items():
        if "W" in arms and arms["W"]:
            m = arms["W"][0]["meta"]
            key = (m["dataset"], m["size"], m["arch"], m["loss"])
            w_map[key] = arms["W"]

    for cname, arms in cells.items():
        if "W" not in arms:
            m = next(iter(arms.values()))[0]["meta"]
            key = (m["dataset"], m["size"], m["arch"], m["loss"])
            if key in w_map:
                arms["W"] = w_map[key]

    label_cache: dict[tuple[str, int], np.ndarray] = {}
    summary: dict[str, Any] = {"cells": {}, "total_new_runs": 0}
    pvals_to_adjust: list[tuple[str, str, float]] = []

    for cname in sorted(cells.keys()):
        arms = cells[cname]
        ref_meta = next(iter(arms.values()))[0]["meta"]
        ds, sz = ref_meta["dataset"], int(ref_meta["size"])
        tail_classes = tuple(DATASET_SPECS[ds]["tail_classes"])
        if (ds, sz) not in label_cache:
            label_cache[(ds, sz)] = load_medmnist_arrays(ds, sz)["test_labels"]
        y_test = label_cache[(ds, sz)]

        arm_stats: dict[str, Any] = {}
        for aname, runs in sorted(arms.items()):
            rs = sorted(runs, key=lambda r: r["meta"]["seed"])
            # Only count non-shared runs toward total_new_runs
            if rs[0]["meta"]["cell"] == cname:
                summary["total_new_runs"] += len(rs)

            pkeys = sorted(rs[0]["probe_G_softmax"].keys(), key=float)
            entry: dict[str, Any] = {
                "tail_macro_recall": _ms([r["clean_test"]["tail_macro_recall"] for r in rs]),
                "macro_f1": _ms([r["clean_test"]["macro_f1"] for r in rs]),
                "macro_auc": _ms([r["clean_test"]["macro_auc"] for r in rs]),
                "tail_auc": _ms([r["clean_test"]["tail_auc"] for r in rs]),
                "ece_15": _ms([r["clinical_calibration"]["ece_15"] for r in rs]),
                "brier_score": _ms([r["clinical_calibration"]["brier_score"] for r in rs]),
                "tail_sens_at_90spec": _ms([r["clinical_calibration"]["tail_sens_at_90spec"] for r in rs]),
                "mi_sigma_mean": _ms([r["meta"]["mi_sigma_mean"] for r in rs]),
                "oracle_delta_argmax": _ms([r["oracle_tail_noise_probe"]["oracle_delta_argmax_recall"] for r in rs]),
                "bias_refit_tail_recall": _ms([r["posthoc_bias_refit"]["tail_macro_recall"] for r in rs]),
                "probe_G_softmax": {k: _ms([r["probe_G_softmax"][k] for r in rs]) for k in pkeys},
            }

            if aname == "I" and rs[0].get("remediation"):
                rems = [r["remediation"] for r in rs if r.get("remediation")]
                rem_agg: dict[str, Any] = {
                    "frozen_clean_crt": {
                        "tail_macro_recall": _ms([rv["frozen_clean_crt"]["tail_macro_recall"] for rv in rems]),
                        "macro_f1": _ms([rv["frozen_clean_crt"]["macro_f1"] for rv in rems]),
                        "macro_auc": _ms([rv["frozen_clean_crt"]["macro_auc"] for rv in rems]),
                    }
                }
                for method in ("late_annealing", "uniform_noise_annealing", "nca_cure"):
                    if method in rems[0]:
                        gkeys = sorted(rems[0][method]["probe_G"].keys(), key=float)
                        rem_agg[method] = {
                            "tail_macro_recall": _ms([rv[method]["clean_test"]["tail_macro_recall"] for rv in rems]),
                            "macro_f1": _ms([rv[method]["clean_test"]["macro_f1"] for rv in rems]),
                            "macro_auc": _ms([rv[method]["clean_test"]["macro_auc"] for rv in rems]),
                            "ece_15": _ms([rv[method]["clinical_calibration"]["ece_15"] for rv in rems]),
                            "brier_score": _ms([rv[method]["clinical_calibration"]["brier_score"] for rv in rems]),
                            "tail_sens_at_90spec": _ms([rv[method]["clinical_calibration"]["tail_sens_at_90spec"] for rv in rems]),
                            "max_abs_G_band": _ms([rv[method]["max_abs_G_band"] for rv in rems]),
                            "pass_rate_0.10": round(float(np.mean([1.0 if rv[method]["passes_safety_gate_0.10"] else 0.0 for rv in rems])), 4),
                            "probe_G": {k: _ms([rv[method]["probe_G"][k] for rv in rems]) for k in gkeys},
                        }
                entry["remediation"] = rem_agg
            arm_stats[aname] = entry

        decomp: dict[str, Any] = {}
        bootstrap: dict[str, Any] = {}
        if all(a in arms for a in ("W", "I", "P", "U_tail")):
            common_seeds = sorted(
                set(r["meta"]["seed"] for r in arms["W"])
                & set(r["meta"]["seed"] for r in arms["I"])
                & set(r["meta"]["seed"] for r in arms["P"])
                & set(r["meta"]["seed"] for r in arms["U_tail"])
            )
            by_arm = {
                a: {r["meta"]["seed"]: np.asarray(r["test_preds"], dtype=np.int64) for r in arms[a]}
                for a in ("W", "I", "P", "U_tail")
            }
            if common_seeds:
                pr_W = [by_arm["W"][s] for s in common_seeds]
                pr_I = [by_arm["I"][s] for s in common_seeds]
                pr_P = [by_arm["P"][s] for s in common_seeds]
                pr_Ut = [by_arm["U_tail"][s] for s in common_seeds]

                bs_T = paired_bootstrap_tail_recall(pr_W, pr_I, y_test, tail_classes)
                bs_Sp = paired_bootstrap_tail_recall(pr_P, pr_I, y_test, tail_classes)
                bs_St = paired_bootstrap_tail_recall(pr_Ut, pr_I, y_test, tail_classes)
                bootstrap = {"T_W_minus_I": bs_T, "S_perm_P_minus_I": bs_Sp, "S_tail_Utail_minus_I": bs_St}
                pvals_to_adjust.append((cname, "T_W_minus_I", bs_T["p_two_sided"]))
                pvals_to_adjust.append((cname, "S_perm_P_minus_I", bs_Sp["p_two_sided"]))
                pvals_to_adjust.append((cname, "S_tail_Utail_minus_I", bs_St["p_two_sided"]))

                decomp = compute_double_control_decomposition(
                    m_W=arm_stats["W"]["tail_macro_recall"]["mean"],
                    m_I=arm_stats["I"]["tail_macro_recall"]["mean"],
                    m_P=arm_stats["P"]["tail_macro_recall"]["mean"],
                    m_Utail=arm_stats["U_tail"]["tail_macro_recall"]["mean"],
                    ci_T=(bs_T["ci_low"], bs_T["ci_high"]),
                )

        summary["cells"][cname] = {
            "meta": {k: ref_meta[k] for k in ("exp_group", "dataset", "size", "arch", "loss", "component", "perturb_mode", "kappa_sigma")},
            "policy": next(iter(arms.values()))[0]["policy"],
            "arms": arm_stats,
            "decomposition": decomp,
            "paired_bootstrap": bootstrap,
        }

    for key_name in ("T_W_minus_I", "S_perm_P_minus_I", "S_tail_Utail_minus_I"):
        subset = [(cn, p) for cn, kn, p in pvals_to_adjust if kn == key_name]
        if subset:
            adj = holm_bonferroni([p for _, p in subset])
            for (cn, _), p_adj in zip(subset, adj):
                summary["cells"][cn]["paired_bootstrap"][key_name]["p_holm"] = p_adj

    out_json = results_dir / "summary_hiss.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write compact human-readable report
    lines = [f"# HISS Extension Summary ({summary['total_new_runs']} runs)", ""]
    lines.append("## Exp A: Remediation & Clinical Calibration (NCA Cure vs Late Annealing vs Uniform Annealing)")
    lines.append("| Cell | Clean W Rec (ECE / Sens@90) | Raw I Rec (ECE) | LA Rec (max|G| / ECE) | Unif-Ann Rec (max|G| / ECE) | NCA Cure Rec (max|G| / ECE / Sens@90 / Gate) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cn, c in summary["cells"].items():
        if "I" not in c["arms"] or "remediation" not in c["arms"]["I"]:
            continue
        w = c["arms"].get("W", {})
        i_arm = c["arms"]["I"]
        rem = i_arm["remediation"]
        la = rem["late_annealing"]
        ua = rem["uniform_noise_annealing"]
        nc = rem["nca_cure"]
        w_str = f"{w['tail_macro_recall']['mean']:.3f} ({w['ece_15']['mean']:.3f}/{w['tail_sens_at_90spec']['mean']:.3f})" if w else "—"
        lines.append(
            f"| `{cn}` | {w_str} | {i_arm['tail_macro_recall']['mean']:.3f} ({i_arm['ece_15']['mean']:.3f}) | "
            f"{la['tail_macro_recall']['mean']:.3f} ({la['max_abs_G_band']['mean']:.3f}/{la['ece_15']['mean']:.3f}) | "
            f"{ua['tail_macro_recall']['mean']:.3f} ({ua['max_abs_G_band']['mean']:.3f}/{ua['ece_15']['mean']:.3f}) | "
            f"{nc['tail_macro_recall']['mean']:.3f} ({nc['max_abs_G_band']['mean']:.3f}/{nc['ece_15']['mean']:.3f}/{nc['tail_sens_at_90spec']['mean']:.3f}/pass={nc['pass_rate_0.10']:.0%}) |"
        )

    lines += ["", "## Exp B & C: Double-Control Attribution (ViT-B/16, ResNet-50, Speckle, Poisson, Photometric)"]
    lines.append("| Cell | Mode | W | I | P | U_tail | S_perm | S_tail [95% CI] | p_Holm | AUC (W/I/P) | Oracle Δ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|")
    for cn, c in summary["cells"].items():
        if not c.get("decomposition"):
            continue
        a = c["arms"]
        d = c["decomposition"]
        bs = c["paired_bootstrap"]["S_tail_Utail_minus_I"]
        lines.append(
            f"| `{cn}` | {c['meta']['perturb_mode']} | {a['W']['tail_macro_recall']['mean']:.3f} | "
            f"{a['I']['tail_macro_recall']['mean']:.3f} | {a['P']['tail_macro_recall']['mean']:.3f} | "
            f"{a['U_tail']['tail_macro_recall']['mean']:.3f} | {d['S_perm']:+.3f} | "
            f"{d['S_tail']:+.3f} [{bs['ci_low']:+.2f},{bs['ci_high']:+.2f}] | {bs.get('p_holm', 1.0):.4f} | "
            f"{a['W']['macro_auc']['mean']:.2f}/{a['I']['macro_auc']['mean']:.2f}/{a['P']['macro_auc']['mean']:.2f} | "
            f"{a['I']['oracle_delta_argmax']['mean']:+.3f} |"
        )

    (results_dir / "summary_hiss.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and summary_hiss.md ({summary['total_new_runs']} runs)")
    return summary


if __name__ == "__main__":
    aggregate_hiss()
