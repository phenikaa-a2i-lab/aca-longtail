"""Fast reviewer-response control experiments for HISS submission:
  1. Matched-budget Late Annealing control (identical 0.5*lr cosine decay & 5/10 epochs as NCA)
     on Derma-224 WCE, Pneu-224 WCE, Breast-224 WCE, and Breast-224 Speckle (3 seeds each).
  2. Sensitivity sweep over lambda_nc in {0.0, 0.5, 1.0, 2.0, 5.0} on Derma-224 WCE (3 seeds).
  3. Exact wall-clock runtime measurement of NCA remediation & G(sigma) probing.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aca_data import DATASET_SPECS, build_aca_policy, build_arm_strength_vectors, load_medmnist_arrays
from aca_models import LongTailLoss, build_model
from aca_probes import compute_classification_metrics, predict_logits
from hiss_extensions import (
    _to_nchw_uint8,
    compute_clinical_calibration_metrics,
    gpu_perturb_batch,
    run_general_probe_G,
    set_all_seeds,
)

OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss_controls")


def _eval_model(
    model: nn.Module,
    x_te: torch.Tensor,
    te_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    device: torch.device,
    perturb_mode: str,
    probe_grid: tuple[float, ...],
    s_max: float,
) -> dict[str, Any]:
    t0 = time.time()
    lg = predict_logits(model, x_te, device, batch_size=256)
    pr = torch.softmax(torch.from_numpy(lg), dim=1).numpy()
    cls_m = compute_classification_metrics(pr, te_labels, tail_classes)
    cal_m = compute_clinical_calibration_metrics(pr, te_labels, tail_classes)
    t_p0 = time.time()
    g_curve = run_general_probe_G(
        model, x_te, te_labels, tail_classes, device,
        perturb_mode=perturb_mode, grid=probe_grid, n_mc=3,
    )
    probe_sec = round(time.time() - t_p0, 2)
    band_vals = [abs(v) for k, v in g_curve.items() if 0.0 < float(k) <= s_max + 1e-6]
    max_g = round(max(band_vals) if band_vals else 0.0, 6)
    return {
        "clean_test": cls_m,
        "clinical_calibration": cal_m,
        "probe_G": g_curve,
        "max_abs_G_band": max_g,
        "passes_0.10": bool(max_g <= 0.10),
        "probe_sec": probe_sec,
        "eval_total_sec": round(time.time() - t0, 2),
    }


def _run_matched_la(
    arm_i_model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    tr_labels: np.ndarray,
    policy: Any,
    criterion: nn.Module,
    lr: float,
    batch_size: int,
    eff_epochs: int,
    device: torch.device,
    perturb_mode: str,
) -> tuple[nn.Module, float]:
    """Matched-budget Late Annealing: exact same lr*0.5, cosine decay, and epoch count as NCA."""
    t0 = time.time()
    m = copy.deepcopy(arm_i_model).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr * 0.5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    p_base, s_base = build_arm_strength_vectors("I", tr_labels, policy)
    p_t = torch.from_numpy(p_base).to(x_tr.device)
    s_t = torch.from_numpy(s_base).to(x_tr.device)
    n_train = len(tr_labels)

    for a_ep in range(1, eff_epochs + 1):
        m.train()
        frac = max(0.0, 1.0 - (a_ep / float(eff_epochs)))
        order = torch.randperm(n_train, device=x_tr.device)
        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].to(device, non_blocking=True).float() / 255.0
            yb = y_tr[idx].to(device, non_blocking=True)
            pb = p_t[idx].to(device, non_blocking=True) * frac
            sb = s_t[idx].to(device, non_blocking=True) * frac
            xb_aug = gpu_perturb_batch(xb, pb, sb, perturb_mode=perturb_mode)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = criterion(m(xb_aug), yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        sched.step()
    return m, round(time.time() - t0, 2)


def _run_nca_lambda(
    arm_i_model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    n_train: int,
    criterion: nn.Module,
    lr: float,
    batch_size: int,
    eff_epochs: int,
    device: torch.device,
    perturb_mode: str,
    s_max: float,
    lam_kl: float,
) -> tuple[nn.Module, float]:
    t0 = time.time()
    m = copy.deepcopy(arm_i_model).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr * 0.5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    for _ in range(eff_epochs):
        m.train()
        order = torch.randperm(n_train, device=x_tr.device)
        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].to(device, non_blocking=True).float() / 255.0
            yb = y_tr[idx].to(device, non_blocking=True)
            bsz = xb.size(0)
            p_zero = torch.zeros(bsz, device=device, dtype=xb.dtype)
            s_unif = torch.rand(bsz, device=device, dtype=xb.dtype) * float(s_max)
            xb_noisy = gpu_perturb_batch(xb, p_zero, s_unif, perturb_mode=perturb_mode)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                z_clean = m(xb)
                z_noisy = m(xb_noisy)
                loss_cls = 0.5 * criterion(z_clean, yb) + 0.5 * criterion(z_noisy, yb)
                if lam_kl > 0.0:
                    p_clean = F.softmax(z_clean.float().detach(), dim=1)
                    log_p_noisy = F.log_softmax(z_noisy.float(), dim=1)
                    loss = loss_cls + lam_kl * F.kl_div(log_p_noisy, p_clean, reduction="batchmean")
                else:
                    loss = loss_cls
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        sched.step()
    return m, round(time.time() - t0, 2)


def train_arm_i(
    ds: str,
    perturb_mode: str,
    component: str,
    sigma_0: float,
    kappa_sigma: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    arrs: dict[str, np.ndarray],
) -> tuple[nn.Module, Any, nn.Module, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor, np.ndarray]:
    set_all_seeds(seed)
    spec = DATASET_SPECS[ds]
    n_classes = int(spec["n_classes"])
    tail_classes = tuple(spec["tail_classes"])

    tr_imgs, tr_labels = arrs["train_images"], arrs["train_labels"]
    va_imgs, va_labels = arrs["val_images"], arrs["val_labels"]
    te_imgs, te_labels = arrs["test_images"], arrs["test_labels"]

    policy = build_aca_policy(
        tr_labels, n_classes, tail_classes,
        component=component, sigma_0=sigma_0, kappa_sigma=kappa_sigma,
    )
    x_tr = _to_nchw_uint8(tr_imgs).to(device)
    y_tr = torch.from_numpy(tr_labels.astype(np.int64)).to(device)
    x_va = _to_nchw_uint8(va_imgs).to(device)
    x_te = _to_nchw_uint8(te_imgs).to(device)

    model = build_model("resnet18", in_channels=int(spec["channels"]), n_classes=n_classes, use_pretrained=True).to(device)
    criterion = LongTailLoss("weighted_ce", policy.class_counts, policy.r_c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    p_vec_np, s_vec_np = build_arm_strength_vectors("I", tr_labels, policy)
    p_vec = torch.from_numpy(p_vec_np).to(device)
    s_vec = torch.from_numpy(s_vec_np).to(device)
    n_train = len(tr_labels)

    best_val_auc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].float() / 255.0
            yb = y_tr[idx]
            xb_aug = gpu_perturb_batch(xb, p_vec[idx], s_vec[idx], perturb_mode=perturb_mode)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = criterion(model(xb_aug), yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
        scheduler.step()
        if ep == epochs or ep == max(1, epochs // 2) or ep >= max(1, epochs - 3):
            val_lg = predict_logits(model, x_va, device, batch_size=256)
            val_pr = torch.softmax(torch.from_numpy(val_lg), dim=1).numpy()
            val_m = compute_classification_metrics(val_pr, va_labels, tail_classes)
            if val_m["macro_auc"] > best_val_auc:
                best_val_auc = val_m["macro_auc"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return model, policy, criterion, x_tr, y_tr, tr_labels, x_te, te_labels


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.time()

    specs = [
        ("derma224_wce", "dermamnist", "gaussian", "both", 0.01, 0.05, 10, 128, 3e-4, 5, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12, True),
        ("pneu224_wce", "pneumoniamnist", "gaussian", "both", 0.01, 0.05, 10, 128, 3e-4, 5, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12, False),
        ("breast224_wce", "breastmnist", "gaussian", "both", 0.01, 0.05, 12, 64, 3e-4, 10, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12, False),
        ("breast224_speckle", "breastmnist", "speckle", "noise_only", 0.02, 0.15, 12, 64, 3e-4, 10, (0.0, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30), 0.20, False),
    ]

    summary: dict[str, Any] = {"matched_la": {}, "lambda_sweep": {}}
    arr_cache: dict[str, dict[str, np.ndarray]] = {}

    for tag, ds, pmode, comp, s0, ks, ep, bs, lr, eff_ep, pgrid, smax, do_sweep in specs:
        if ds not in arr_cache:
            arr_cache.clear()
            arr_cache[ds] = load_medmnist_arrays(ds, 224)
        tail_classes = tuple(DATASET_SPECS[ds]["tail_classes"])

        mla_runs = []
        nca_time_runs = []
        sweep_runs: dict[str, list[dict[str, Any]]] = {str(l): [] for l in (0.0, 0.5, 1.0, 2.0, 5.0)}

        for seed in (42, 43, 44):
            model, policy, crit, x_tr, y_tr, tr_lbl, x_te, te_lbl = train_arm_i(
                ds, pmode, comp, s0, ks, ep, bs, lr, seed, device, arr_cache[ds]
            )
            # Matched-budget Late Annealing (identical 0.5*lr cosine & eff_ep as NCA)
            m_la, t_la = _run_matched_la(model, x_tr, y_tr, tr_lbl, policy, crit, lr, bs, eff_ep, device, pmode)
            r_la = _eval_model(m_la, x_te, te_lbl, tail_classes, device, pmode, pgrid, smax)
            r_la["train_sec"] = t_la
            r_la["seed"] = seed
            mla_runs.append(r_la)

            # Time NCA at lambda=2.0 (and run full lambda sweep on derma224_wce)
            lams = (0.0, 0.5, 1.0, 2.0, 5.0) if do_sweep else (2.0,)
            for lam in lams:
                m_nca, t_nca = _run_nca_lambda(
                    model, x_tr, y_tr, len(tr_lbl), crit, lr, bs, eff_ep, device, pmode, smax, lam
                )
                r_nca = _eval_model(m_nca, x_te, te_lbl, tail_classes, device, pmode, pgrid, smax)
                r_nca["train_sec"] = t_nca
                r_nca["seed"] = seed
                if do_sweep:
                    sweep_runs[str(lam)].append(r_nca)
                if lam == 2.0:
                    nca_time_runs.append(r_nca)

            print(
                f"[{tag} s{seed}] Matched-LA ({eff_ep}ep, 0.5x lr): rec={r_la['clean_test']['tail_macro_recall']:.3f} "
                f"maxG={r_la['max_abs_G_band']:.3f} ece={r_la['clinical_calibration']['ece_15']:.3f} ({t_la:.1f}s) | "
                f"NCA (2.0): rec={nca_time_runs[-1]['clean_test']['tail_macro_recall']:.3f} "
                f"maxG={nca_time_runs[-1]['max_abs_G_band']:.3f} ({nca_time_runs[-1]['train_sec']:.1f}s)",
                flush=True,
            )

        def _agg(runs: list[dict[str, Any]]) -> dict[str, Any]:
            return {
                "tail_recall_mean": round(float(np.mean([r["clean_test"]["tail_macro_recall"] for r in runs])), 4),
                "tail_recall_std": round(float(np.std([r["clean_test"]["tail_macro_recall"] for r in runs], ddof=1)), 4),
                "macro_auc_mean": round(float(np.mean([r["clean_test"]["macro_auc"] for r in runs])), 4),
                "ece_mean": round(float(np.mean([r["clinical_calibration"]["ece_15"] for r in runs])), 4),
                "brier_mean": round(float(np.mean([r["clinical_calibration"]["brier_score"] for r in runs])), 4),
                "sens90_mean": round(float(np.mean([r["clinical_calibration"]["tail_sens_at_90spec"] for r in runs])), 4),
                "max_abs_G_mean": round(float(np.mean([r["max_abs_G_band"] for r in runs])), 4),
                "max_abs_G_std": round(float(np.std([r["max_abs_G_band"] for r in runs], ddof=1)), 4),
                "pass_count": int(sum(1 for r in runs if r["passes_0.10"])),
                "n_seeds": len(runs),
                "train_sec_mean": round(float(np.mean([r["train_sec"] for r in runs])), 2),
                "probe_sec_mean": round(float(np.mean([r["probe_sec"] for r in runs])), 2),
            }

        summary["matched_la"][tag] = {
            "eff_epochs": eff_ep,
            "matched_late_annealing": _agg(mla_runs),
            "nca_2.0_timed": _agg(nca_time_runs),
        }
        if do_sweep:
            summary["lambda_sweep"][tag] = {k: _agg(v) for k, v in sweep_runs.items()}

    out_path = OUT_DIR / "controls_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"DONE controls in {(time.time() - t_all)/60.0:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
