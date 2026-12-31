"""Critical control C1: does the dormant shortcut survive *truly clean* fine-tuning?

For each cell x seed, train one collapsed Arm I checkpoint, then apply to the SAME checkpoint:
  raw_I            : no repair (reference)
  la_std_decay     : paper's standard Late Annealing (0.25x lr, 5 ep, class-indexed noise decaying 80%->0%)
  la_matched_decay : matched-budget decaying LA (0.5x lr cosine, eff_ep)
  clean_ft_025     : PURE clean full fine-tuning, sigma=0 from epoch 1 (0.25x lr, 5 ep)  [matches LA std budget]
  clean_ft_05      : PURE clean full fine-tuning, sigma=0 from epoch 1 (0.5x lr cosine, eff_ep) [matches NCA budget]
  clean_ft_long    : PURE clean full fine-tuning (0.5x lr cosine, 2*eff_ep)
  crt_frozen       : frozen backbone + fresh linear head on clean features (15 ep) -> now probed with G
  nca_2.0          : NCA reference (0.5x lr cosine, eff_ep, lambda=2.0)
Each model is evaluated on clean test metrics + off-manifold probe max|G| over the gate band.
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

from aca_data import DATASET_SPECS, build_arm_strength_vectors, load_medmnist_arrays
from hiss_extensions import gpu_perturb_batch, run_general_probe_G
from run_hiss_review_controls import _eval_model, _run_nca_lambda, train_arm_i

OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss_controls")


def finetune(
    base: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    tr_labels: np.ndarray,
    policy: Any,
    criterion: nn.Module,
    lr: float,
    lr_mult: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
    perturb_mode: str,
    noise: str,          # "clean" or "decay_indexed"
    cosine: bool,
) -> tuple[nn.Module, float]:
    t0 = time.time()
    m = copy.deepcopy(base).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr * lr_mult, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)) if cosine else None
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    p_base, s_base = build_arm_strength_vectors("I", tr_labels, policy)
    p_t = torch.from_numpy(p_base).to(device)
    s_t = torch.from_numpy(s_base).to(device)
    n = len(tr_labels)
    for ep in range(1, epochs + 1):
        m.train()
        frac = max(0.0, 1.0 - ep / float(epochs)) if noise == "decay_indexed" else 0.0
        order = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = order[i : i + batch_size]
            xb = x_tr[idx].float() / 255.0
            yb = y_tr[idx]
            if frac > 0.0:
                xb = gpu_perturb_batch(xb, p_t[idx] * frac, s_t[idx] * frac, perturb_mode=perturb_mode)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                loss = criterion(m(xb), yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
        if sched is not None:
            sched.step()
    return m, round(time.time() - t0, 2)


def crt_model(base: nn.Module, x_tr: torch.Tensor, tr_labels: np.ndarray, device: torch.device, epochs: int = 15) -> tuple[nn.Module, float]:
    """Frozen-backbone clean cRT that returns a full model (backbone + new head) so it can be probed."""
    t0 = time.time()
    m = copy.deepcopy(base).to(device)
    m.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, x_tr.size(0), 256):
            xb = x_tr[i : i + 256].float() / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                feats.append(m.extract_features(xb).float())
    X = torch.cat(feats, 0)
    y = torch.tensor(tr_labels, dtype=torch.long, device=device)
    k = m.classifier.out_features
    counts = np.bincount(tr_labels, minlength=k).astype(np.float64)
    inv = 1.0 / np.maximum(counts, 1.0)
    w = torch.tensor(inv / inv.sum() * k, dtype=torch.float32, device=device)
    head = nn.Linear(m.classifier.in_features, k).to(device)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(epochs):
        perm = torch.randperm(X.size(0), device=device)
        for i in range(0, X.size(0), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            F.cross_entropy(head(X[idx]), y[idx], weight=w).backward()
            opt.step()
    m.classifier = head
    return m, round(time.time() - t0, 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    specs = [
        ("derma224_wce", "dermamnist", "gaussian", "both", 0.01, 0.05, 10, 128, 3e-4, 5, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12),
        ("pneu224_wce", "pneumoniamnist", "gaussian", "both", 0.01, 0.05, 10, 128, 3e-4, 5, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12),
        ("breast224_wce", "breastmnist", "gaussian", "both", 0.01, 0.05, 12, 64, 3e-4, 10, (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20), 0.12),
        ("breast224_speckle", "breastmnist", "speckle", "noise_only", 0.02, 0.15, 12, 64, 3e-4, 10, (0.0, 0.02, 0.04, 0.08, 0.12, 0.20, 0.30), 0.20),
    ]
    methods = ["raw_I", "la_std_decay", "la_matched_decay", "clean_ft_025", "clean_ft_05", "clean_ft_long", "crt_frozen", "nca_2.0"]
    runs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    cache: dict[str, dict[str, np.ndarray]] = {}
    t_all = time.time()

    for tag, ds, pmode, comp, s0, ks, ep, bs, lr, eff, pgrid, smax in specs:
        if ds not in cache:
            cache.clear()
            cache[ds] = load_medmnist_arrays(ds, 224)
        tail = tuple(DATASET_SPECS[ds]["tail_classes"])
        runs[tag] = {m: [] for m in methods}
        for seed in (42, 43, 44):
            base, pol, crit, x_tr, y_tr, tr_lbl, x_te, te_lbl = train_arm_i(ds, pmode, comp, s0, ks, ep, bs, lr, seed, device, cache[ds])
            ev = lambda mdl: _eval_model(mdl, x_te, te_lbl, tail, device, pmode, pgrid, smax)

            res: dict[str, dict[str, Any]] = {}
            res["raw_I"] = ev(base); res["raw_I"]["train_sec"] = 0.0
            for name, mult, n_ep, noise, cos in [
                ("la_std_decay", 0.25, 5, "decay_indexed", False),
                ("la_matched_decay", 0.5, eff, "decay_indexed", True),
                ("clean_ft_025", 0.25, 5, "clean", False),
                ("clean_ft_05", 0.5, eff, "clean", True),
                ("clean_ft_long", 0.5, 2 * eff, "clean", True),
            ]:
                mdl, t = finetune(base, x_tr, y_tr, tr_lbl, pol, crit, lr, mult, n_ep, bs, device, pmode, noise, cos)
                res[name] = ev(mdl); res[name]["train_sec"] = t
                del mdl
            mdl, t = crt_model(base, x_tr, tr_lbl, device)
            res["crt_frozen"] = ev(mdl); res["crt_frozen"]["train_sec"] = t
            mdl, t = _run_nca_lambda(base, x_tr, y_tr, len(tr_lbl), crit, lr, bs, eff, device, pmode, smax, 2.0)
            res["nca_2.0"] = ev(mdl); res["nca_2.0"]["train_sec"] = t
            del mdl
            torch.cuda.empty_cache()

            for m in methods:
                res[m]["seed"] = seed
                runs[tag][m].append(res[m])
            print(f"[{tag} s{seed}] " + " | ".join(
                f"{m}: rec={res[m]['clean_test']['tail_macro_recall']:.3f} G={res[m]['max_abs_G_band']:.3f}" for m in methods
            ), flush=True)

    summary: dict[str, Any] = {}
    for tag, mm in runs.items():
        summary[tag] = {}
        for m, rr in mm.items():
            g = [r["max_abs_G_band"] for r in rr]
            summary[tag][m] = {
                "tail_recall_mean": round(float(np.mean([r["clean_test"]["tail_macro_recall"] for r in rr])), 4),
                "macro_auc_mean": round(float(np.mean([r["clean_test"]["macro_auc"] for r in rr])), 4),
                "ece_mean": round(float(np.mean([r["clinical_calibration"]["ece_15"] for r in rr])), 4),
                "max_abs_G_mean": round(float(np.mean(g)), 4),
                "max_abs_G_min": round(float(np.min(g)), 4),
                "max_abs_G_max": round(float(np.max(g)), 4),
                "pass_count": int(sum(1 for r in rr if r["passes_0.10"])),
                "probe_G_mean": {k: round(float(np.mean([r["probe_G"][k] for r in rr])), 4) for k in rr[0]["probe_G"]},
                "train_sec_mean": round(float(np.mean([r["train_sec"] for r in rr])), 2),
            }
    (OUT_DIR / "clean_ft_control_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "clean_ft_control_runs.json").write_text(json.dumps(runs, indent=1) + "\n")
    print(f"DONE in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
