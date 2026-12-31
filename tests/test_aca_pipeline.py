"""Standalone unit tests for the MedMNIST+ double-control attribution pipeline.

Runs completely offline with zero external dataset downloads required.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.aggregate_results import holm_bonferroni, paired_bootstrap_tail_recall
from scripts.train_aca_benchmark import build_campaign_grid, train_single_run
from src.aca_data import (
    build_aca_policy,
    build_arm_strength_vectors,
    empirical_mutual_info,
    subsample_train_imbalance,
)
from src.aca_probes import compute_double_control_decomposition


def _mock_derma_arrays(n_train: int = 210, n_val: int = 35, n_test: int = 70, size: int = 28) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(123)
    # Skewed 7-class label counts matching DermaMNIST long-tail pattern
    tr_y = np.array([0] * 10 + [1] * 15 + [2] * 25 + [3] * 6 + [4] * 25 + [5] * 120 + [6] * 9, dtype=np.int64)
    va_y = np.tile(np.arange(7, dtype=np.int64), n_val // 7)
    te_y = np.tile(np.arange(7, dtype=np.int64), n_test // 7)
    return {
        "train_images": rng.integers(0, 256, size=(len(tr_y), size, size, 3), dtype=np.uint8),
        "train_labels": tr_y,
        "val_images": rng.integers(0, 256, size=(len(va_y), size, size, 3), dtype=np.uint8),
        "val_labels": va_y,
        "test_images": rng.integers(0, 256, size=(len(te_y), size, size, 3), dtype=np.uint8),
        "test_labels": te_y,
    }


def test_double_control_mi_and_tail_strength_invariants() -> None:
    arrs = _mock_derma_arrays()
    y = arrs["train_labels"]
    tail = (0, 3, 6)
    pol = build_aca_policy(y, 7, tail, component="noise_only", kappa_sigma=0.20)

    assert pol.is_non_degenerate
    assert pol.n_distinct_sigma >= 2
    assert np.all(pol.p_c == 0.0)

    _, s_I = build_arm_strength_vectors("I", y, pol)
    _, s_P = build_arm_strength_vectors("P", y, pol, rng=np.random.default_rng(0))
    _, s_Ut = build_arm_strength_vectors("U_tail", y, pol)
    _, s_W = build_arm_strength_vectors("W", y, pol)

    assert empirical_mutual_info(y, s_I) > 0.5
    assert empirical_mutual_info(y, s_P) < 0.15
    assert empirical_mutual_info(y, s_Ut) == 0.0
    assert np.all(s_W == 0.0)
    assert abs(float(s_I.mean()) - float(s_P.mean())) < 1e-6
    tail_mask = np.isin(y, list(tail))
    assert abs(float(s_I[tail_mask].mean()) - float(s_Ut[tail_mask].mean())) < 1e-5


def test_degenerate_clip_detection() -> None:
    y = np.array([0] * 100 + [1] * 10)
    pol_deg = build_aca_policy(y, 2, (1,), component="both", p_min=0.5, p_max=0.5)
    assert not pol_deg.is_non_degenerate
    assert pol_deg.n_distinct_p == 1
    assert pol_deg.n_distinct_sigma == 1


def test_valid_share_rule_opposite_and_same_signs() -> None:
    dec = compute_double_control_decomposition(m_W=0.60, m_I=0.58, m_P=0.65, m_Utail=0.62, ci_T=(0.005, 0.04))
    assert dec["valid_share_perm"] is False
    assert dec["share_perm"] is None
    assert dec["valid_share_tail"] is False
    assert dec["share_tail"] is None

    dec_ok = compute_double_control_decomposition(m_W=0.60, m_I=0.45, m_P=0.55, m_Utail=0.54, ci_T=(0.05, 0.25))
    assert dec_ok["valid_share_perm"] is True
    assert abs(dec_ok["share_perm"] - (0.10 / 0.15)) < 1e-3
    assert dec_ok["valid_share_tail"] is True
    assert abs(dec_ok["share_tail"] - (0.09 / 0.15)) < 1e-3


def test_train_only_subsampling_imbalance() -> None:
    arrs = _mock_derma_arrays()
    _, y_sub = subsample_train_imbalance(arrs["train_images"], arrs["train_labels"], 7, target_rho=5.0, seed=42)
    counts = np.bincount(y_sub, minlength=7)
    assert counts.max() / counts.min() <= 5.01


def test_bootstrap_and_holm_bonferroni() -> None:
    y = np.array([0] * 20 + [1] * 20)
    pred_good = y.copy()
    pred_bad = np.ones_like(y)
    bs = paired_bootstrap_tail_recall([pred_good], [pred_bad], y, tail_classes=(0,), n_boot=200, seed=7)
    assert bs["diff"] == 1.0
    assert bs["ci_low"] == 1.0
    adj = holm_bonferroni([0.001, 0.02, 0.5])
    assert adj == [0.003, 0.04, 0.5]


def test_end_to_end_training_and_reversibility_smoke() -> None:
    arrs = _mock_derma_arrays()
    res = train_single_run(
        dataset_name="dermamnist",
        size=28,
        arch="small_cnn",
        loss_name="weighted_ce",
        arm="I",
        component="both",
        seed=42,
        epochs=1,
        batch_size=64,
        lr=1e-3,
        run_reversibility=True,
        anneal_epochs=1,
        use_pretrained=False,
        device=torch.device("cpu"),
        cached_arrays=arrs,
    )
    assert res["meta"]["nan_batches"] == 0
    assert "0.08" in res["probe_G_softmax"]
    assert "frozen_clean_crt" in res["reversibility"]
    assert "late_annealing" in res["reversibility"]
    assert "0.08" in res["reversibility"]["late_annealing_probe_G"]


def test_campaign_grid_and_included_summary_tables() -> None:
    grid = build_campaign_grid()
    assert len(grid) == 297
    summary_path = REPO_ROOT / "results" / "summary_tables.json"
    assert summary_path.is_file()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(data["cells"]) == 21
