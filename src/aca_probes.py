"""Evaluation metrics, double-control decomposition, triangulated probes, and reversibility."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score


def compute_classification_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    tail_classes: tuple[int, ...],
) -> dict[str, Any]:
    """Compute clean-test tail recall (macro & pooled), macro-F1, macro-AUC, per-class recall."""
    n_classes = probs.shape[1]
    preds = probs.argmax(axis=1)
    per_class_rec: list[float] = []
    for c in range(n_classes):
        mask = labels == c
        per_class_rec.append(float(np.mean(preds[mask] == c)) if np.any(mask) else 0.0)

    tail_idx = list(tail_classes)
    tail_macro_recall = float(np.mean([per_class_rec[c] for c in tail_idx]))
    tail_mask = np.isin(labels, tail_idx)
    tail_pooled_recall = float(np.mean(preds[tail_mask] == labels[tail_mask])) if np.any(tail_mask) else 0.0

    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))

    if n_classes == 2:
        macro_auc = float(roc_auc_score(labels, probs[:, 1]))
        tail_auc = macro_auc
    else:
        aucs: list[float] = []
        for c in range(n_classes):
            y_bin = (labels == c).astype(np.int64)
            if 0 < y_bin.sum() < len(y_bin):
                aucs.append(float(roc_auc_score(y_bin, probs[:, c])))
            else:
                aucs.append(float("nan"))
        macro_auc = float(np.nanmean(aucs))
        tail_auc = float(np.nanmean([aucs[c] for c in tail_idx]))

    return {
        "tail_macro_recall": round(tail_macro_recall, 5),
        "tail_pooled_recall": round(tail_pooled_recall, 5),
        "macro_f1": round(macro_f1, 5),
        "macro_auc": round(macro_auc, 5),
        "tail_auc": round(tail_auc, 5),
        "per_class_recall": [round(x, 5) for x in per_class_rec],
    }


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    x_uint8: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
    noise_sigma: float = 0.0,
    per_sample_sigma: torch.Tensor | None = None,
    seed: int = 12345,
) -> np.ndarray:
    """Compute FP32 logits cleanly in batches, optionally adding deterministic Gaussian noise."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n = x_uint8.size(0)
    chunks: list[np.ndarray] = []
    for i in range(0, n, batch_size):
        xb = x_uint8[i : i + batch_size].to(device, non_blocking=True).float() / 255.0
        if per_sample_sigma is not None:
            sig = per_sample_sigma[i : i + batch_size].to(device).view(-1, 1, 1, 1)
            eps = torch.randn(xb.shape, generator=gen, device=device, dtype=xb.dtype)
            xb = torch.clamp(xb + eps * sig, 0.0, 1.0)
        elif noise_sigma > 0.0:
            eps = torch.randn(xb.shape, generator=gen, device=device, dtype=xb.dtype)
            xb = torch.clamp(xb + eps * float(noise_sigma), 0.0, 1.0)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
            logits = model(xb)
        chunks.append(logits.float().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def run_softmax_noise_probe_G(
    model: nn.Module,
    test_x_uint8: torch.Tensor,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    device: torch.device,
    sigma_grid: tuple[float, ...] = (0.0, 0.01, 0.02, 0.04, 0.08, 0.12, 0.20),
    n_mc: int = 3,
) -> dict[str, float]:
    """Compute G(sigma_probe) = E_{clean non-tail x}[p_tail(x + sigma*eps) - p_tail(x)].

    Strictly measures softmax probability mass on tail classes (NOT argmax — W3).
    """
    non_tail_mask = ~np.isin(test_labels, list(tail_classes))
    x_nt = test_x_uint8[non_tail_mask]
    tail_idx = list(tail_classes)

    clean_logits = predict_logits(model, x_nt, device, noise_sigma=0.0)
    clean_probs = torch.softmax(torch.from_numpy(clean_logits), dim=1).numpy()
    p_tail_clean = clean_probs[:, tail_idx].sum(axis=1)

    out: dict[str, float] = {}
    for sig in sigma_grid:
        if sig == 0.0:
            out["0.00"] = 0.0
            continue
        diffs: list[float] = []
        for mc in range(n_mc):
            lg = predict_logits(model, x_nt, device, noise_sigma=sig, seed=1000 + mc * 97 + int(sig * 1000))
            pr = torch.softmax(torch.from_numpy(lg), dim=1).numpy()
            p_tail_noisy = pr[:, tail_idx].sum(axis=1)
            diffs.append(float(np.mean(p_tail_noisy - p_tail_clean)))
        out[f"{sig:.2f}"] = round(float(np.mean(diffs)), 6)
    return out


def run_oracle_tail_noise_probe(
    model: nn.Module,
    test_x_uint8: torch.Tensor,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    sigma_c: np.ndarray,
    device: torch.device,
    n_mc: int = 3,
) -> dict[str, float]:
    """Oracle probe (W3): inject class-matched training sigma_y into clean tail test images
    and measure predicted-class (argmax) tail recall change. Analytical oracle only.
    """
    tail_mask = np.isin(test_labels, list(tail_classes))
    x_tail = test_x_uint8[tail_mask]
    y_tail = test_labels[tail_mask]
    sig_vec = torch.tensor(sigma_c[y_tail], dtype=torch.float32)

    clean_lg = predict_logits(model, x_tail, device, noise_sigma=0.0)
    clean_rec = float(np.mean(clean_lg.argmax(axis=1) == y_tail))

    noisy_recs: list[float] = []
    for mc in range(n_mc):
        lg = predict_logits(model, x_tail, device, per_sample_sigma=sig_vec, seed=5000 + mc * 131)
        noisy_recs.append(float(np.mean(lg.argmax(axis=1) == y_tail)))
    noisy_rec = float(np.mean(noisy_recs))
    return {
        "clean_tail_pooled_recall": round(clean_rec, 5),
        "oracle_noisy_tail_pooled_recall": round(noisy_rec, 5),
        "oracle_delta_argmax_recall": round(noisy_rec - clean_rec, 5),
    }


def compute_double_control_decomposition(
    m_W: float,
    m_I: float,
    m_P: float,
    m_Utail: float,
    ci_T: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute T, L_perm, S_perm, L_tail, S_tail with strict valid share rule (W2)."""
    T = m_W - m_I
    L_perm = m_W - m_P
    S_perm = m_P - m_I
    L_tail = m_W - m_Utail
    S_tail = m_Utail - m_I

    ci_excludes_zero = True if ci_T is None else (ci_T[0] > 0.0 or ci_T[1] < 0.0)

    def _share(S: float, L: float) -> tuple[float | None, bool]:
        if not ci_excludes_zero or abs(T) < 1e-9:
            return None, False
        ratio = S / T
        same_sign = (L * S >= 0.0) and (0.0 <= ratio <= 1.0)
        return (round(ratio, 4) if same_sign else None), bool(same_sign)

    share_perm, valid_perm = _share(S_perm, L_perm)
    share_tail, valid_tail = _share(S_tail, L_tail)
    sign_agree = (S_perm * S_tail) > 0.0 or (abs(S_perm) < 1e-6 and abs(S_tail) < 1e-6)

    return {
        "T": round(T, 5),
        "L_perm": round(L_perm, 5),
        "S_perm": round(S_perm, 5),
        "share_perm": share_perm,
        "valid_share_perm": valid_perm,
        "L_tail": round(L_tail, 5),
        "S_tail": round(S_tail, 5),
        "share_tail": share_tail,
        "valid_share_tail": valid_tail,
        "sign_agree_P_Utail": bool(sign_agree),
    }


def run_posthoc_bias_refit(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
) -> dict[str, Any]:
    """Fit K-parameter L2-regularized additive logit bias b on balanced-weighted val split."""
    n_classes = val_logits.shape[1]
    counts = np.bincount(val_labels, minlength=n_classes).astype(np.float64)
    inv = 1.0 / np.maximum(counts, 1.0)
    w = torch.tensor((inv / inv.sum()) * n_classes, dtype=torch.float32)

    z_val = torch.tensor(val_logits, dtype=torch.float32)
    y_val = torch.tensor(val_labels, dtype=torch.long)
    b = nn.Parameter(torch.zeros(n_classes, dtype=torch.float32))
    opt = torch.optim.LBFGS([b], lr=0.5, max_iter=50)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(z_val + b.unsqueeze(0), y_val, weight=w) + 1e-2 * (b ** 2).sum()
        loss.backward()
        return loss

    try:
        opt.step(closure)
        b_np = b.detach().numpy()
        if not np.all(np.isfinite(b_np)):
            b_np = np.zeros(n_classes, dtype=np.float32)
    except Exception:
        b_np = np.zeros(n_classes, dtype=np.float32)

    adj_probs = torch.softmax(torch.tensor(test_logits + b_np[None, :], dtype=torch.float32), dim=1).numpy()
    return compute_classification_metrics(adj_probs, test_labels, tail_classes)


def run_frozen_clean_crt(
    model: nn.Module,
    train_x_uint8: torch.Tensor,
    train_labels: np.ndarray,
    test_x_uint8: torch.Tensor,
    test_labels: np.ndarray,
    tail_classes: tuple[int, ...],
    device: torch.device,
    epochs: int = 15,
) -> dict[str, Any]:
    """Reversibility probe: freeze Arm I backbone and retrain linear head on clean balanced features."""
    model.eval()
    feats_tr: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, train_x_uint8.size(0), 256):
            xb = train_x_uint8[i : i + 256].to(device).float() / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                f = model.extract_features(xb)
            feats_tr.append(f.float().cpu())
    X_tr = torch.cat(feats_tr, dim=0).to(device)
    y_tr = torch.tensor(train_labels, dtype=torch.long, device=device)

    feats_te: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, test_x_uint8.size(0), 256):
            xb = test_x_uint8[i : i + 256].to(device).float() / 255.0
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.float16):
                f = model.extract_features(xb)
            feats_te.append(f.float().cpu())
    X_te = torch.cat(feats_te, dim=0).to(device)

    n_classes = model.classifier.out_features
    counts = np.bincount(train_labels, minlength=n_classes).astype(np.float64)
    inv = 1.0 / np.maximum(counts, 1.0)
    w = torch.tensor((inv / inv.sum()) * n_classes, dtype=torch.float32, device=device)

    head = copy.deepcopy(model.classifier).to(device)
    nn.init.normal_(head.weight, std=0.01)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(epochs):
        perm = torch.randperm(X_tr.size(0), device=device)
        for i in range(0, X_tr.size(0), 256):
            idx = perm[i : i + 256]
            opt.zero_grad()
            loss = F.cross_entropy(head(X_tr[idx]), y_tr[idx], weight=w)
            loss.backward()
            opt.step()

    with torch.no_grad():
        probs = torch.softmax(head(X_te), dim=1).cpu().numpy()
    return compute_classification_metrics(probs, test_labels, tail_classes)
