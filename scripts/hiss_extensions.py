"""HISS Journal Extension Benchmark Runner:
  Exp A: Verified Constructive Cure — Noise-Consistency Clean Annealing (NCA) + Clinical Calibration
         (ECE, Brier, Tail Sensitivity @ 90% Specificity) across all 3 clinical modalities (224px + Derma-28).
  Exp B: Architecture Generality — Vision Transformer (ViT-B/16) & ResNet-50 on DermaMNIST-224
         across Double-Control arms (W, I, P, U_tail) + Late Annealing + Frozen cRT + NCA Cure.
  Exp C: Clinically Realistic Physics & Photometric Perturbations on 224x224 MedMNIST+:
         - BreastMNIST-224: Multiplicative Ultrasound Speckle Noise
         - PneumoniaMNIST-224: Poisson Quantum Shot Noise (Low-Dose X-ray)
         - DermaMNIST-224: Photometric Brightness/Contrast Illumination Jitter

Writes exclusively to `experiments_real/results_hiss/` (leaving the original 297 runs untouched).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_curve

from aca_data import (
    DATASET_SPECS,
    build_aca_policy,
    build_arm_strength_vectors,
    empirical_mutual_info,
    load_medmnist_arrays,
)
from aca_models import LongTailLoss, build_model
from aca_probes import (
    compute_classification_metrics,
    predict_logits,
    run_frozen_clean_crt,
    run_posthoc_bias_refit,
    run_softmax_noise_probe_G,
)

HISS_RESULTS_ROOT = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss")


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_nchw_uint8(imgs_nhwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(imgs_nhwc.transpose(0, 3, 1, 2)))


def compute_clinical_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    tail_classes: tuple[int, ...],
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute ECE-15, multiclass Brier score, and macro tail sensitivity at >=90% specificity."""
    n, k = probs.shape
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)

    # 15-bin Expected Calibration Error
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (confidences > lo) & (confidences <= hi) if b > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / float(n)) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))

    # Multiclass Brier score (mean squared error across probability vector)
    y_onehot = np.zeros_like(probs, dtype=np.float64)
    y_onehot[np.arange(n), labels] = 1.0
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # Tail sensitivity at >=90% specificity (1-vs-rest ROC per tail class)
    sens_list: list[float] = []
    for c in tail_classes:
        y_bin = (labels == c).astype(np.int64)
        if 0 < y_bin.sum() < len(y_bin):
            fpr, tpr, _ = roc_curve(y_bin, probs[:, c])
            valid = fpr <= 0.10 + 1e-12
            sens_list.append(float(np.max(tpr[valid])) if np.any(valid) else 0.0)
    tail_sens_90 = float(np.mean(sens_list)) if sens_list else 0.0

    return {
        "ece_15": round(ece, 5),
        "brier_score": round(brier, 5),
        "tail_sens_at_90spec": round(tail_sens_90, 5),
    }


def gpu_perturb_batch(
    x_01: torch.Tensor,
    p_flip: torch.Tensor,
    strength: torch.Tensor,
    perturb_mode: str = "gaussian",
    gen: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply per-sample horizontal flip + modality-specific perturbation in [0, 1] space."""
    out = x_01
    bsz = out.size(0)
    dev = out.device

    if torch.any(p_flip > 0):
        u = torch.rand(bsz, generator=gen, device=dev) if gen is not None else torch.rand(bsz, device=dev)
        flip_mask = (u < p_flip).view(-1, 1, 1, 1)
        out = torch.where(flip_mask, torch.flip(out, dims=[3]), out)

    if not torch.any(strength > 0):
        return out

    s = strength.view(-1, 1, 1, 1)
    if perturb_mode == "gaussian":
        eps = torch.randn(out.shape, generator=gen, device=dev, dtype=out.dtype) if gen is not None else torch.randn_like(out)
        return torch.clamp(out + eps * s, 0.0, 1.0)

    if perturb_mode == "speckle":
        # Multiplicative ultrasound speckle: x * (1 + sigma * eps)
        eps = torch.randn(out.shape, generator=gen, device=dev, dtype=out.dtype) if gen is not None else torch.randn_like(out)
        return torch.clamp(out * (1.0 + eps * s), 0.0, 1.0)

    if perturb_mode == "poisson":
        # Low-dose X-ray Poisson quantum shot noise: Var(x_noisy) = x / lambda = x * sigma^2
        # For samples with s == 0, leave untouched
        active = s > 0
        lam = torch.where(active, torch.clamp(1.0 / torch.clamp(s ** 2, min=1e-5), min=4.0, max=25000.0), torch.ones_like(s))
        rate = torch.clamp(out * lam, min=0.0)
        if gen is not None:
            sampled = torch.poisson(rate, generator=gen) / lam
        else:
            sampled = torch.poisson(rate) / lam
        return torch.where(active, torch.clamp(sampled, 0.0, 1.0), out)

    if perturb_mode == "photometric":
        # Dermoscopy illumination jitter: per-image contrast & brightness shift in [-s, +s]
        if gen is not None:
            u_c = torch.rand((bsz, 1, 1, 1), generator=gen, device=dev, dtype=out.dtype) * 2.0 - 1.0
            u_b = torch.rand((bsz, 1, 1, 1), generator=gen, device=dev, dtype=out.dtype) * 2.0 - 1.0
        else:
            u_c = torch.rand((bsz, 1, 1, 1), device=dev, dtype=out.dtype) * 2.0 - 1.0
            u_b = torch.rand((bsz, 1, 1, 1), device=dev, dtype=out.dtype) * 2.0 - 1.0
        contrast = 1.0 + u_c * s
        brightness = u_b * s
        return torch.clamp(out * contrast + brightness, 0.0, 1.0)

    raise ValueError(f"Unknown perturb_mode: {perturb_mode}")


@torch.no_grad()
def predict_logits_perturbed(
    model: nn.Module,
    x_uint8: torch.Tensor,
    device: torch.device,
    perturb_mode: str = "gaussian",
    strength_scalar: float = 0.0,
    per_sample_strength: torch.Tensor | None = None,
    batch_size: int = 256,
    seed: int = 12345,
) -> np.ndarray:
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n = x_uint8.size(0)
    chunks: list[np.ndarray] = []
    for i in range(0, n, batch_size):
        xb = x_uint8[i : i + batch_size].to(device, non_blocking=True).float() / 255.0
        bsz = xb.size(0)
        p_zero = torch.zeros(bsz, device=device, dtype=xb.dtype)
        if per_sample_strength is not None:
            sb = per_sample_strength[i : i + batch_size].to(device, dtype=xb.dtype)
            xb = gpu_perturb_batch(xb, p_zero, sb, perturb_mode=perturb_mode, gen=gen)
        elif strength_scalar > 0.0:
            sb = torch.full((bsz,), float(strength_scalar), device=device, dtype=xb.dtype)
            xb = gpu_perturb_batch(xb, p_zero, sb, perturb_mode=perturb_mode, gen=gen)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            lg = model(xb)
        chunks.append(lg.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def run_general_probe_G(
    model: nn.Module,
    test_x_uint8: torch.Tensor,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    device: torch.device,
    perturb_mode: str = "gaussian",
    grid: tuple[float, ...] = (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20),
    n_mc: int = 3,
) -> dict[str, float]:
    """Compute generalized non-tail softmax perturbation probe G_mode(s)."""
    non_tail_mask = ~np.isin(test_labels, list(tail_classes))
    x_nt = test_x_uint8[non_tail_mask]
    tail_idx = list(tail_classes)

    clean_lg = predict_logits_perturbed(model, x_nt, device, perturb_mode=perturb_mode, strength_scalar=0.0)
    clean_pr = torch.softmax(torch.from_numpy(clean_lg), dim=1).numpy()
    p_tail_clean = clean_pr[:, tail_idx].sum(axis=1)

    out: dict[str, float] = {}
    for s in grid:
        if s == 0.0:
            out["0.00"] = 0.0
            continue
        diffs: list[float] = []
        for mc in range(n_mc):
            lg = predict_logits_perturbed(
                model, x_nt, device, perturb_mode=perturb_mode, strength_scalar=s,
                seed=2000 + mc * 97 + int(s * 1000),
            )
            pr = torch.softmax(torch.from_numpy(lg), dim=1).numpy()
            diffs.append(float(np.mean(pr[:, tail_idx].sum(axis=1) - p_tail_clean)))
        out[f"{s:.2f}"] = round(float(np.mean(diffs)), 6)
    return out


def run_general_oracle_probe(
    model: nn.Module,
    test_x_uint8: torch.Tensor,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    sigma_c: np.ndarray,
    device: torch.device,
    perturb_mode: str = "gaussian",
    n_mc: int = 3,
) -> dict[str, float]:
    tail_mask = np.isin(test_labels, list(tail_classes))
    x_tail = test_x_uint8[tail_mask]
    y_tail = test_labels[tail_mask]
    s_vec = torch.tensor(sigma_c[y_tail], dtype=torch.float32)

    clean_lg = predict_logits_perturbed(model, x_tail, device, perturb_mode=perturb_mode, strength_scalar=0.0)
    clean_rec = float(np.mean(clean_lg.argmax(axis=1) == y_tail))

    noisy_recs: list[float] = []
    for mc in range(n_mc):
        lg = predict_logits_perturbed(
            model, x_tail, device, perturb_mode=perturb_mode, per_sample_strength=s_vec,
            seed=6000 + mc * 131,
        )
        noisy_recs.append(float(np.mean(lg.argmax(axis=1) == y_tail)))
    noisy_rec = float(np.mean(noisy_recs))
    return {
        "clean_tail_pooled_recall": round(clean_rec, 5),
        "oracle_noisy_tail_pooled_recall": round(noisy_rec, 5),
        "oracle_delta_argmax_recall": round(noisy_rec - clean_rec, 5),
    }


def run_remediation_suite(
    arm_i_model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    tr_labels: np.ndarray,
    x_te: torch.Tensor,
    te_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    policy: Any,
    criterion: nn.Module,
    lr: float,
    batch_size: int,
    device: torch.device,
    perturb_mode: str = "gaussian",
    probe_grid: tuple[float, ...] = (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20),
    anneal_epochs: int = 5,
    nca_sigma_max: float = 0.12,
    nca_lambda_kl: float = 2.0,
) -> dict[str, Any]:
    """Compare 4 post-training repairs on the exact same Arm I checkpoint:
       1. Frozen-backbone clean cRT (15 ep)
       2. Standard Late Annealing (linear decay to clean)
       3. Uniform-Noise Clean Annealing (ablation: lambda_kl = 0, label-independent uniform noise)
       4. Noise-Consistency Clean Annealing (NCA, proposed cure: lambda_kl > 0 + label-independent noise)
    """
    n_train = len(tr_labels)
    out: dict[str, Any] = {}

    # 1. Frozen clean cRT
    out["frozen_clean_crt"] = run_frozen_clean_crt(
        arm_i_model, x_tr, tr_labels, x_te, te_labels, tail_classes, device, epochs=15
    )

    def _eval_repaired(m: nn.Module) -> dict[str, Any]:
        lg = predict_logits(m, x_te, device, batch_size=256)
        pr = torch.softmax(torch.from_numpy(lg), dim=1).numpy()
        cls_m = compute_classification_metrics(pr, te_labels, tail_classes)
        cal_m = compute_clinical_calibration_metrics(pr, te_labels, tail_classes)
        g_curve = run_general_probe_G(
            m, x_te, te_labels, tail_classes, device,
            perturb_mode=perturb_mode, grid=probe_grid, n_mc=3,
        )
        # Max absolute G across clinical sensor-noise band (<= nca_sigma_max)
        band_vals = [abs(v) for k, v in g_curve.items() if 0.0 < float(k) <= nca_sigma_max + 1e-6]
        max_abs_g = round(max(band_vals) if band_vals else 0.0, 6)
        return {
            "clean_test": cls_m,
            "clinical_calibration": cal_m,
            "probe_G": g_curve,
            "max_abs_G_band": max_abs_g,
            "passes_safety_gate_0.10": bool(max_abs_g <= 0.10),
        }

    # 2. Standard Late Annealing (matches paper_tsp exactly)
    std_model = copy.deepcopy(arm_i_model).to(device)
    opt_s = torch.optim.AdamW(std_model.parameters(), lr=lr * 0.25, weight_decay=1e-4)
    scaler_s = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    p_base, s_base = build_arm_strength_vectors("I", tr_labels, policy)
    p_t = torch.from_numpy(p_base).to(x_tr.device)
    s_t = torch.from_numpy(s_base).to(x_tr.device)
    for a_ep in range(1, anneal_epochs + 1):
        std_model.train()
        frac = max(0.0, 1.0 - (a_ep / float(anneal_epochs)))
        order = torch.randperm(n_train, device=x_tr.device)
        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].to(device, non_blocking=True).float() / 255.0
            yb = y_tr[idx].to(device, non_blocking=True)
            pb = p_t[idx].to(device, non_blocking=True) * frac
            sb = s_t[idx].to(device, non_blocking=True) * frac
            xb_aug = gpu_perturb_batch(xb, pb, sb, perturb_mode=perturb_mode)
            opt_s.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = criterion(std_model(xb_aug), yb)
            if torch.isfinite(loss):
                scaler_s.scale(loss).backward()
                scaler_s.unscale_(opt_s)
                nn.utils.clip_grad_norm_(std_model.parameters(), 1.0)
                scaler_s.step(opt_s)
                scaler_s.update()
    out["late_annealing"] = _eval_repaired(std_model)

    # 3 & 4. Uniform-Noise Annealing (lambda_kl=0) vs. NCA Cure (lambda_kl=nca_lambda_kl)
    # On small cohorts (N < 1000, e.g. BreastMNIST N=546), ensure enough optimizer steps (>= 10 epochs)
    eff_epochs = anneal_epochs if n_train >= 1000 else max(anneal_epochs, 10)

    for tag, lam_kl in (("uniform_noise_annealing", 0.0), ("nca_cure", nca_lambda_kl)):
        m_rep = copy.deepcopy(arm_i_model).to(device)
        opt_r = torch.optim.AdamW(m_rep.parameters(), lr=lr * 0.5, weight_decay=1e-4)
        sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(1, eff_epochs))
        scaler_r = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for _ in range(eff_epochs):
            m_rep.train()
            order = torch.randperm(n_train, device=x_tr.device)
            for i in range(0, n_train, batch_size):
                idx = order[i : i + batch_size]
                xb = x_tr[idx].to(device, non_blocking=True).float() / 255.0
                yb = y_tr[idx].to(device, non_blocking=True)
                bsz = xb.size(0)
                p_zero = torch.zeros(bsz, device=device, dtype=xb.dtype)
                # Label-independent uniform perturbation strength in [0, nca_sigma_max] -> I(Y; sigma) = 0
                s_unif = torch.rand(bsz, device=device, dtype=xb.dtype) * float(nca_sigma_max)
                xb_noisy = gpu_perturb_batch(xb, p_zero, s_unif, perturb_mode=perturb_mode)

                opt_r.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                    logits_clean = m_rep(xb)
                    logits_noisy = m_rep(xb_noisy)
                    loss_cls = 0.5 * criterion(logits_clean, yb) + 0.5 * criterion(logits_noisy, yb)
                    if lam_kl > 0.0:
                        # Symmetric / clean-anchored KL consistency in FP32 for numerical stability
                        p_clean = F.softmax(logits_clean.float().detach(), dim=1)
                        log_p_noisy = F.log_softmax(logits_noisy.float(), dim=1)
                        loss_kl = F.kl_div(log_p_noisy, p_clean, reduction="batchmean")
                        loss = loss_cls + lam_kl * loss_kl
                    else:
                        loss = loss_cls
                if torch.isfinite(loss):
                    scaler_r.scale(loss).backward()
                    scaler_r.unscale_(opt_r)
                    nn.utils.clip_grad_norm_(m_rep.parameters(), 1.0)
                    scaler_r.step(opt_r)
                    scaler_r.update()
            sched_r.step()

        res_rep = _eval_repaired(m_rep)
        res_rep["remediation_epochs"] = eff_epochs
        res_rep["lambda_kl"] = lam_kl
        res_rep["sigma_max"] = nca_sigma_max
        out[tag] = res_rep

    return out


def run_single_hiss_job(job: dict[str, Any], device: torch.device, cached_arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    t0 = time.time()
    seed = int(job["seed"])
    set_all_seeds(seed)

    ds = job["dataset_name"]
    sz = int(job["size"])
    arch = job["arch"]
    loss_name = job["loss_name"]
    arm = job["arm"]
    component = job["component"]
    perturb_mode = job.get("perturb_mode", "gaussian")
    kappa_sigma = float(job["kappa_sigma"])
    sigma_0 = float(job.get("sigma_0", 0.01))
    epochs = int(job["epochs"])
    batch_size = int(job["batch_size"])
    lr = float(job["lr"])
    probe_grid = tuple(job.get("probe_grid", (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20)))
    nca_sigma_max = float(job.get("nca_sigma_max", 0.12))
    nca_lambda_kl = float(job.get("nca_lambda_kl", 2.0))

    spec = DATASET_SPECS[ds]
    n_classes = int(spec["n_classes"])
    tail_classes = tuple(spec["tail_classes"])

    tr_imgs, tr_labels = cached_arrays["train_images"], cached_arrays["train_labels"]
    va_imgs, va_labels = cached_arrays["val_images"], cached_arrays["val_labels"]
    te_imgs, te_labels = cached_arrays["test_images"], cached_arrays["test_labels"]

    policy = build_aca_policy(
        tr_labels, n_classes, tail_classes,
        component=component, sigma_0=sigma_0, kappa_sigma=kappa_sigma,
    )

    x_tr = _to_nchw_uint8(tr_imgs)
    y_tr = torch.from_numpy(tr_labels.astype(np.int64))
    x_va = _to_nchw_uint8(va_imgs).to(device)
    x_te = _to_nchw_uint8(te_imgs).to(device)
    if device.type == "cuda" and x_tr.numel() <= 1_200_000_000:
        x_tr = x_tr.to(device)
        y_tr = y_tr.to(device)

    model = build_model(arch, in_channels=int(spec["channels"]), n_classes=n_classes, use_pretrained=True).to(device)
    criterion = LongTailLoss(loss_name, policy.class_counts, policy.r_c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n_train = len(tr_labels)
    rng_perm = np.random.default_rng(seed * 1009 + 17)
    mi_sigma_samples: list[float] = []
    mi_flip_samples: list[float] = []
    best_val_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    nan_batches = 0

    for ep in range(1, epochs + 1):
        model.train()
        p_vec_np, s_vec_np = build_arm_strength_vectors(arm, tr_labels, policy, rng=rng_perm)
        if ep in (1, max(1, epochs // 2), epochs):
            mi_sigma_samples.append(empirical_mutual_info(tr_labels, s_vec_np))
            mi_flip_samples.append(empirical_mutual_info(tr_labels, p_vec_np))

        p_vec = torch.from_numpy(p_vec_np).to(x_tr.device)
        s_vec = torch.from_numpy(s_vec_np).to(x_tr.device)
        order = torch.randperm(n_train, device=x_tr.device)

        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].to(device, non_blocking=True).float() / 255.0
            yb = y_tr[idx].to(device, non_blocking=True)
            pb = p_vec[idx].to(device, non_blocking=True)
            sb = s_vec[idx].to(device, non_blocking=True)

            xb_aug = gpu_perturb_batch(xb, pb, sb, perturb_mode=perturb_mode)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                logits = model(xb_aug)
                loss = criterion(logits, yb)

            if not torch.isfinite(loss):
                nan_batches += 1
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        if ep == epochs or ep == max(1, epochs // 2) or ep >= max(1, epochs - 3):
            val_lg = predict_logits(model, x_va, device, batch_size=max(128, batch_size))
            val_pr = torch.softmax(torch.from_numpy(val_lg), dim=1).numpy()
            val_m = compute_classification_metrics(val_pr, va_labels, tail_classes)
            if val_m["macro_auc"] > best_val_auc:
                best_val_auc = val_m["macro_auc"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    val_logits = predict_logits(model, x_va, device, batch_size=256)
    test_logits = predict_logits(model, x_te, device, batch_size=256)
    test_probs = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    clean_metrics = compute_classification_metrics(test_probs, te_labels, tail_classes)
    calib_metrics = compute_clinical_calibration_metrics(test_probs, te_labels, tail_classes)

    probe_G = run_general_probe_G(
        model, x_te, te_labels, tail_classes, device,
        perturb_mode=perturb_mode, grid=probe_grid, n_mc=3,
    )
    oracle_probe = run_general_oracle_probe(
        model, x_te, te_labels, tail_classes, policy.sigma_c, device,
        perturb_mode=perturb_mode, n_mc=3,
    )
    bias_refit = run_posthoc_bias_refit(val_logits, va_labels, test_logits, te_labels, tail_classes)

    remediation: dict[str, Any] = {}
    if arm == "I" and job.get("run_remediation", True):
        remediation = run_remediation_suite(
            model, x_tr, y_tr, tr_labels, x_te, te_labels, tail_classes,
            policy, criterion, lr, batch_size, device,
            perturb_mode=perturb_mode, probe_grid=probe_grid,
            anneal_epochs=5, nca_sigma_max=nca_sigma_max, nca_lambda_kl=nca_lambda_kl,
        )

    elapsed = round(time.time() - t0, 2)
    return {
        "meta": {
            "exp_group": job["exp_group"],
            "cell": job["cell"],
            "dataset": ds,
            "size": sz,
            "arch": arch,
            "loss": loss_name,
            "arm": arm,
            "component": component,
            "perturb_mode": perturb_mode,
            "target_rho": "native",
            "kappa_sigma": kappa_sigma,
            "seed": seed,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "best_val_auc": round(best_val_auc, 5),
            "nan_batches": nan_batches,
            "elapsed_sec": elapsed,
            "mi_sigma_mean": round(float(np.mean(mi_sigma_samples)), 5),
            "mi_flip_mean": round(float(np.mean(mi_flip_samples)), 5),
        },
        "policy": policy.to_dict(),
        "clean_test": clean_metrics,
        "clinical_calibration": calib_metrics,
        "probe_G_softmax": probe_G,
        "oracle_tail_noise_probe": oracle_probe,
        "posthoc_bias_refit": bias_refit,
        "remediation": remediation,
        "test_preds": test_probs.argmax(axis=1).astype(int).tolist(),
    }


def build_hiss_extension_grid() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    seeds3 = (42, 43, 44)

    # ------------------------------------------------------------------
    # Exp A: NCA Cure + Uniform-Annealing Ablation + Clinical Calibration
    #        across all 3 modalities (224px ResNet-18 + Derma-28 SmallCNN)
    # ------------------------------------------------------------------
    exp_a_specs = [
        ("expA_derma224_wce", "dermamnist", 224, "resnet18", "weighted_ce", 10, 128, 3e-4),
        ("expA_derma224_bs", "dermamnist", 224, "resnet18", "balanced_softmax", 10, 128, 3e-4),
        ("expA_pneu224_wce", "pneumoniamnist", 224, "resnet18", "weighted_ce", 10, 128, 3e-4),
        ("expA_breast224_wce", "breastmnist", 224, "resnet18", "weighted_ce", 12, 64, 3e-4),
        ("expA_derma28_wce", "dermamnist", 28, "small_cnn", "weighted_ce", 25, 128, 1e-3),
    ]
    for cell, ds, sz, arch, loss_name, ep, bs, lr in exp_a_specs:
        for arm in ("W", "I"):
            for seed in seeds3:
                jobs.append(dict(
                    exp_group="expA_nca_cure", cell=cell,
                    dataset_name=ds, size=sz, arch=arch, loss_name=loss_name,
                    arm=arm, component="both", perturb_mode="gaussian",
                    kappa_sigma=0.05, seed=seed, epochs=ep, batch_size=bs, lr=lr,
                    nca_sigma_max=0.12, nca_lambda_kl=2.0,
                ))

    # ------------------------------------------------------------------
    # Exp B: Architecture Generality (ViT-B/16 & ResNet-50 on Derma-224)
    # ------------------------------------------------------------------
    for cell, arch, bs, lr in [
        ("expB_derma224_vit_b_16_wce", "vit_b_16", 64, 1e-4),
        ("expB_derma224_resnet50_wce", "resnet50", 64, 3e-4),
    ]:
        for arm in ("W", "I", "P", "U_tail"):
            for seed in seeds3:
                jobs.append(dict(
                    exp_group="expB_arch_generality", cell=cell,
                    dataset_name="dermamnist", size=224, arch=arch, loss_name="weighted_ce",
                    arm=arm, component="both", perturb_mode="gaussian",
                    kappa_sigma=0.05, seed=seed, epochs=10, batch_size=bs, lr=lr,
                    nca_sigma_max=0.12, nca_lambda_kl=2.0,
                ))

    # ------------------------------------------------------------------
    # Exp C: Clinically Realistic Physics & Photometric Perturbations
    #   1) BreastMNIST-224: Multiplicative Ultrasound Speckle Noise
    #   2) PneumoniaMNIST-224: Low-Dose X-Ray Poisson Quantum Shot Noise
    #   3) DermaMNIST-224: Dermoscopy Brightness/Contrast Illumination Jitter
    # ------------------------------------------------------------------
    exp_c_specs = [
        (
            "expC_breast224_speckle", "breastmnist", 224, "resnet18", 12, 64, 3e-4,
            "speckle", 0.02, 0.15, (0.0, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30), 0.20,
        ),
        (
            "expC_pneu224_poisson", "pneumoniamnist", 224, "resnet18", 10, 128, 3e-4,
            "poisson", 0.01, 0.12, (0.0, 0.02, 0.04, 0.08, 0.12, 0.20, 0.25), 0.15,
        ),
        (
            "expC_derma224_photometric", "dermamnist", 224, "resnet18", 10, 128, 3e-4,
            "photometric", 0.02, 0.30, (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40), 0.30,
        ),
    ]
    for cell, ds, sz, arch, ep, bs, lr, pmode, s0, ks, pgrid, nca_smax in exp_c_specs:
        for arm in ("I", "P", "U_tail"):  # Shares Clean W with Exp A on identical dataset/arch/loss
            for seed in seeds3:
                jobs.append(dict(
                    exp_group="expC_clinical_perturbations", cell=cell,
                    dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                    arm=arm, component="noise_only", perturb_mode=pmode,
                    sigma_0=s0, kappa_sigma=ks, seed=seed, epochs=ep, batch_size=bs, lr=lr,
                    probe_grid=pgrid, nca_sigma_max=nca_smax, nca_lambda_kl=2.0,
                ))

    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description="Run HISS journal extension experiments.")
    p.add_argument("--out-dir", type=Path, default=HISS_RESULTS_ROOT)
    p.add_argument("--filter", default="", help="Substring filter on cell or exp_group")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Fast smoke test for NCA + ViT + speckle/poisson/photo")
    args = p.parse_args()

    jobs = build_hiss_extension_grid()
    if args.filter:
        jobs = [j for j in jobs if args.filter in j["cell"] or args.filter in j["exp_group"]]
    if args.smoke:
        jobs = [
            dict(
                exp_group="smoke", cell="smoke_breast_nca",
                dataset_name="breastmnist", size=224, arch="resnet18", loss_name="weighted_ce",
                arm="I", component="both", perturb_mode="gaussian",
                kappa_sigma=0.05, seed=42, epochs=6, batch_size=64, lr=3e-4,
                nca_sigma_max=0.12, nca_lambda_kl=2.0,
            ),
            dict(
                exp_group="smoke", cell="smoke_breast_speckle",
                dataset_name="breastmnist", size=224, arch="resnet18", loss_name="weighted_ce",
                arm="I", component="noise_only", perturb_mode="speckle",
                sigma_0=0.02, kappa_sigma=0.15, seed=42, epochs=6, batch_size=64, lr=3e-4,
                probe_grid=(0.0, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30), nca_sigma_max=0.20, nca_lambda_kl=2.0,
            ),
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"HISS Extensions: {len(jobs)} jobs on device={device} -> {args.out_dir}", flush=True)

    array_cache: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    t_start = time.time()
    completed = 0
    skipped = 0

    for idx, j in enumerate(jobs, 1):
        out_path = args.out_dir / j["cell"] / f"{j['arm']}_seed{j['seed']}.json"
        if args.skip_existing and out_path.is_file():
            skipped += 1
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)
        key = (j["dataset_name"], j["size"])
        if key not in array_cache:
            if j["size"] == 224 and len(array_cache) >= 2:
                array_cache.clear()
            array_cache[key] = load_medmnist_arrays(j["dataset_name"], j["size"])

        res = run_single_hiss_job(j, device, array_cache[key])
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        completed += 1

        cm = res["clean_test"]
        cal = res["clinical_calibration"]
        rem = res.get("remediation", {})
        nca_str = ""
        if "nca_cure" in rem:
            nc = rem["nca_cure"]
            la = rem["late_annealing"]
            nca_str = (
                f" | LA:rec={la['clean_test']['tail_macro_recall']:.3f},maxG={la['max_abs_G_band']:.3f}"
                f" | NCA:rec={nc['clean_test']['tail_macro_recall']:.3f},maxG={nc['max_abs_G_band']:.3f}"
            )
        print(
            f"[{idx:2d}/{len(jobs)}] {j['cell']} | {j['arm']:6s} s{j['seed']} | "
            f"rec={cm['tail_macro_recall']:.3f} auc={cm['macro_auc']:.3f} ece={cal['ece_15']:.3f}"
            f"{nca_str} ({res['meta']['elapsed_sec']:.1f}s)",
            flush=True,
        )

    print(
        f"HISS EXTENSIONS DONE! completed={completed} skipped={skipped} wall={(time.time() - t_start)/60.0:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
