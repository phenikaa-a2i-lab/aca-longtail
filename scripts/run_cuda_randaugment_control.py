"""R1 Ecological-Validity Control: Class-Indexed RandAugment-Style Pipelines (CUDA-style).

Tests Proposition 1's mechanistic boundary on realistic multi-operation RandAugment-style
medical imaging pools (DermaMNIST-224, ResNet-18, WCE, 3 seeds: 42, 43, 44):
  1. `randaug_geom_photo` : Class-indexed pool of SAFE geometric + global photometric ops
     (horizontal/vertical flips, 90/180/270 deg rotations, global brightness/contrast jitter).
     No high-frequency pixel noise.
  2. `randaug_with_noise` : Identical geometric + global photometric pool PLUS a high-frequency
     additive Gaussian sensor-noise op (as found in Albumentations/MONAI medical pipelines)
     whose strength scales with class rarity.

For each pool, runs the full double-control design (W, I, P, U_tail), measures clean tail
macro-recall, Macro-AUC, ECE-15, and off-manifold probe max|G(sigma)|, and applies NCA
remediation to Arm I when it fails the |G| <= 0.10 gate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from aca_data import DATASET_SPECS, build_aca_policy, build_arm_strength_vectors, load_medmnist_arrays
from aca_models import LongTailLoss, build_model
from aca_probes import compute_classification_metrics, predict_logits
from hiss_extensions import (
    _to_nchw_uint8,
    compute_clinical_calibration_metrics,
    run_general_probe_G,
    set_all_seeds,
)
from run_hiss_review_controls import _eval_model, _run_nca_lambda

OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss_controls")
PROBE_GRID = (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20)
S_MAX = 0.12


def apply_randaug_pool(
    x: torch.Tensor,
    p_vec: torch.Tensor,
    s_vec: torch.Tensor,
    include_noise: bool,
) -> torch.Tensor:
    """Apply a realistic multi-op medical RandAugment pool with class-indexed strength (p_vec, s_vec).

    Every sample undergoes:
      - Random horizontal flip with prob p_vec
      - Random vertical flip with prob 0.5 * p_vec
      - Random 90/180/270 deg rotation with prob 0.5 * p_vec
      - Global brightness & contrast jitter with amplitude 0.25 * (p_vec / 0.90)
      - If include_noise=True: additive Gaussian sensor noise with std = s_vec (applied with prob 1.0
        to reflect sensor-grain augmentation in the pipeline, scaled by class rarity)
    """
    bsz = x.size(0)
    out = x.clone()
    dev = x.device

    # 1. Horizontal flip
    h_mask = torch.rand(bsz, device=dev) < p_vec
    if h_mask.any():
        out[h_mask] = torch.flip(out[h_mask], dims=[3])

    # 2. Vertical flip
    v_mask = torch.rand(bsz, device=dev) < (0.5 * p_vec)
    if v_mask.any():
        out[v_mask] = torch.flip(out[v_mask], dims=[2])

    # 3. 90-degree rotation
    r_mask = torch.rand(bsz, device=dev) < (0.5 * p_vec)
    if r_mask.any():
        out[r_mask] = torch.rot90(out[r_mask], k=1, dims=[2, 3])

    # 4. Global brightness & contrast jitter (low-frequency, per-image scalars)
    amp = (0.25 * (p_vec / 0.90)).view(bsz, 1, 1, 1)
    if (amp > 0).any():
        d_con = (torch.rand((bsz, 1, 1, 1), device=dev, dtype=out.dtype) * 2.0 - 1.0) * amp
        d_bri = (torch.rand((bsz, 1, 1, 1), device=dev, dtype=out.dtype) * 2.0 - 1.0) * amp
        out = torch.clamp(out * (1.0 + d_con) + d_bri, 0.0, 1.0)

    # 5. Optional high-frequency pixel noise op
    if include_noise and (s_vec > 0).any():
        eps = torch.randn_like(out)
        out = torch.clamp(out + eps * s_vec.view(bsz, 1, 1, 1), 0.0, 1.0)

    return out


def train_arm(
    arm: str,
    include_noise: bool,
    arrs: dict[str, np.ndarray],
    seed: int,
    device: torch.device,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 3e-4,
) -> tuple[nn.Module, Any, nn.Module, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor, np.ndarray]:
    set_all_seeds(seed)
    spec = DATASET_SPECS["dermamnist"]
    n_classes = int(spec["n_classes"])
    tail_classes = tuple(spec["tail_classes"])

    tr_imgs, tr_labels = arrs["train_images"], arrs["train_labels"]
    va_imgs, va_labels = arrs["val_images"], arrs["val_labels"]
    te_imgs, te_labels = arrs["test_images"], arrs["test_labels"]

    policy = build_aca_policy(
        tr_labels, n_classes, tail_classes,
        component="both", sigma_0=0.01, kappa_sigma=0.05,
    )
    x_tr = _to_nchw_uint8(tr_imgs).to(device)
    y_tr = torch.from_numpy(tr_labels.astype(np.int64)).to(device)
    x_va = _to_nchw_uint8(va_imgs).to(device)
    x_te = _to_nchw_uint8(te_imgs).to(device)

    model = build_model("resnet18", in_channels=3, n_classes=n_classes, use_pretrained=True).to(device)
    criterion = LongTailLoss("weighted_ce", policy.class_counts, policy.r_c).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    n_train = len(tr_labels)
    best_val_auc = -1.0
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        if arm == "P":
            rng = np.random.default_rng(seed * 1000 + ep)
            p_np, s_np = build_arm_strength_vectors("P", tr_labels, policy, rng=rng)
        else:
            p_np, s_np = build_arm_strength_vectors(arm, tr_labels, policy)
        p_t = torch.from_numpy(p_np).to(device)
        s_t = torch.from_numpy(s_np).to(device)

        order = torch.randperm(n_train, device=device)
        for i in range(0, n_train, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].float() / 255.0
            yb = y_tr[idx]
            if arm != "W":
                xb = apply_randaug_pool(xb, p_t[idx], s_t[idx], include_noise=include_noise)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = criterion(model(xb), yb)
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
    arrs = load_medmnist_arrays("dermamnist", 224)
    tail = tuple(DATASET_SPECS["dermamnist"]["tail_classes"])
    t0 = time.time()

    runs: dict[str, dict[str, list[dict[str, Any]]]] = {
        "W": {"shared": []},
        "randaug_geom_photo": {a: [] for a in ("I", "P", "U_tail")},
        "randaug_with_noise": {a: [] for a in ("I", "P", "U_tail", "I_nca")},
    }

    for seed in (42, 43, 44):
        # Shared Clean W baseline
        m_w, _, _, _, _, _, x_te, te_lbl = train_arm("W", False, arrs, seed, device)
        r_w = _eval_model(m_w, x_te, te_lbl, tail, device, "gaussian", PROBE_GRID, S_MAX)
        r_w["seed"] = seed
        runs["W"]["shared"].append(r_w)
        print(f"[W s{seed}] rec={r_w['clean_test']['tail_macro_recall']:.3f} auc={r_w['clean_test']['macro_auc']:.3f} maxG={r_w['max_abs_G_band']:.3f}", flush=True)
        del m_w

        for pool_name, inc_noise in (("randaug_geom_photo", False), ("randaug_with_noise", True)):
            for arm in ("I", "P", "U_tail"):
                m, _, crit, x_tr, y_tr, tr_lbl, x_te, te_lbl = train_arm(arm, inc_noise, arrs, seed, device)
                ev = _eval_model(m, x_te, te_lbl, tail, device, "gaussian", PROBE_GRID, S_MAX)
                ev["seed"] = seed
                runs[pool_name][arm].append(ev)
                print(
                    f"[{pool_name} {arm} s{seed}] rec={ev['clean_test']['tail_macro_recall']:.3f} "
                    f"auc={ev['clean_test']['macro_auc']:.3f} ece={ev['clinical_calibration']['ece_15']:.3f} "
                    f"maxG={ev['max_abs_G_band']:.3f}",
                    flush=True,
                )
                if pool_name == "randaug_with_noise" and arm == "I":
                    m_nca, t_nca = _run_nca_lambda(m, x_tr, y_tr, len(tr_lbl), crit, 3e-4, 128, 5, device, "gaussian", S_MAX, 2.0)
                    ev_nca = _eval_model(m_nca, x_te, te_lbl, tail, device, "gaussian", PROBE_GRID, S_MAX)
                    ev_nca["seed"] = seed
                    ev_nca["train_sec"] = t_nca
                    runs[pool_name]["I_nca"].append(ev_nca)
                    print(
                        f"[{pool_name} I_nca s{seed}] rec={ev_nca['clean_test']['tail_macro_recall']:.3f} "
                        f"auc={ev_nca['clean_test']['macro_auc']:.3f} ece={ev_nca['clinical_calibration']['ece_15']:.3f} "
                        f"maxG={ev_nca['max_abs_G_band']:.3f} ({t_nca:.1f}s)",
                        flush=True,
                    )
                    del m_nca
                del m
                torch.cuda.empty_cache()

    def _agg(rr: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "tail_recall_mean": round(float(np.mean([r["clean_test"]["tail_macro_recall"] for r in rr])), 4),
            "tail_recall_std": round(float(np.std([r["clean_test"]["tail_macro_recall"] for r in rr], ddof=1)), 4),
            "macro_auc_mean": round(float(np.mean([r["clean_test"]["macro_auc"] for r in rr])), 4),
            "ece_mean": round(float(np.mean([r["clinical_calibration"]["ece_15"] for r in rr])), 4),
            "max_abs_G_mean": round(float(np.mean([r["max_abs_G_band"] for r in rr])), 4),
            "pass_count": int(sum(1 for r in rr if r["passes_0.10"])),
            "n_seeds": len(rr),
        }

    summary = {
        "W": _agg(runs["W"]["shared"]),
        "randaug_geom_photo": {a: _agg(rr) for a, rr in runs["randaug_geom_photo"].items()},
        "randaug_with_noise": {a: _agg(rr) for a, rr in runs["randaug_with_noise"].items()},
    }
    (OUT_DIR / "cuda_randaug_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "cuda_randaug_runs.json").write_text(json.dumps(runs, indent=1) + "\n")
    print(f"DONE R1 CUDA RandAugment control in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
