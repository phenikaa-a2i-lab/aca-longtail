"""Real MedMNIST+ data loader, ACA frequency-indexed policy, and double-control arms.

Loads official MedMNIST+ `.npz` archives from local disk with configurable root via
`MEDMNIST_ROOT` environment variable or explicit `root` argument.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MEDMNIST_ROOT = Path(os.environ.get("MEDMNIST_ROOT", REPO_ROOT / "data" / "medmnist"))

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "dermamnist": {
        "n_classes": 7,
        "tail_classes": (0, 3, 6),  # akiec=0, df=3, vasc=6 (bottom-3 rarest)
        "canonical_orientation": False,
        "channels": 3,
        "file_28": "dermamnist.npz",
        "file_224": "dermamnist_224.npz",
    },
    "pneumoniamnist": {
        "n_classes": 2,
        "tail_classes": (0,),  # normal=0 (minority)
        "canonical_orientation": True,  # frontal CXR cardiac left-right asymmetry
        "channels": 1,
        "file_28": "pneumoniamnist.npz",
        "file_224": "pneumoniamnist_224.npz",
    },
    "breastmnist": {
        "n_classes": 2,
        "tail_classes": (0,),  # malignant=0 (minority)
        "canonical_orientation": False,
        "channels": 1,
        "file_28": "breastmnist.npz",
        "file_224": "breastmnist_224.npz",
    },
}


@dataclass
class ACAPolicy:
    """Frequency-indexed adaptive class augmentation strength policy."""

    class_counts: np.ndarray
    r_c: np.ndarray
    p_c: np.ndarray
    sigma_c: np.ndarray
    component: str  # "both" | "noise_only" | "flip_only"
    tail_classes: tuple[int, ...]
    kappa_flip: float
    p_min: float
    p_max: float
    sigma_0: float
    kappa_sigma: float

    @property
    def n_distinct_p(self) -> int:
        return int(len(np.unique(np.round(self.p_c, 6))))

    @property
    def n_distinct_sigma(self) -> int:
        return int(len(np.unique(np.round(self.sigma_c, 6))))

    @property
    def is_non_degenerate(self) -> bool:
        if self.component == "noise_only":
            return self.n_distinct_sigma >= 2
        if self.component == "flip_only":
            return self.n_distinct_p >= 2
        return (self.n_distinct_p >= 2) or (self.n_distinct_sigma >= 2)

    @property
    def tail_strength(self) -> tuple[float, float]:
        idx = list(self.tail_classes)
        w = self.class_counts[idx]
        w_sum = max(1.0, float(w.sum()))
        return float(np.sum(w * self.p_c[idx]) / w_sum), float(np.sum(w * self.sigma_c[idx]) / w_sum)

    @property
    def mean_strength(self) -> tuple[float, float]:
        weights = self.class_counts / max(1.0, float(self.class_counts.sum()))
        return float(np.sum(weights * self.p_c)), float(np.sum(weights * self.sigma_c))

    def to_dict(self) -> dict[str, Any]:
        p_tail, s_tail = self.tail_strength
        p_mean, s_mean = self.mean_strength
        return {
            "component": self.component,
            "class_counts": [int(x) for x in self.class_counts],
            "r_c": [round(float(x), 5) for x in self.r_c],
            "p_c": [round(float(x), 5) for x in self.p_c],
            "sigma_c": [round(float(x), 5) for x in self.sigma_c],
            "n_distinct_p": self.n_distinct_p,
            "n_distinct_sigma": self.n_distinct_sigma,
            "is_non_degenerate": self.is_non_degenerate,
            "p_tail": round(p_tail, 5),
            "sigma_tail": round(s_tail, 5),
            "p_mean": round(p_mean, 5),
            "sigma_mean": round(s_mean, 5),
        }


def build_aca_policy(
    train_labels: np.ndarray,
    n_classes: int,
    tail_classes: tuple[int, ...],
    *,
    component: str = "both",
    kappa_flip: float = 0.5,
    p_min: float = 0.05,
    p_max: float = 0.90,
    sigma_0: float = 0.01,
    kappa_sigma: float = 0.05,
) -> ACAPolicy:
    """Construct exact inverse-frequency ACA policy with explicit component zeroing."""
    if component not in ("both", "noise_only", "flip_only"):
        raise ValueError(f"Unknown component: {component}")
    counts = np.bincount(train_labels.astype(np.int64), minlength=n_classes).astype(np.float64)
    priors = np.maximum(counts, 1.0) / float(counts.sum())
    inv = 1.0 / priors
    r_c = (inv / float(inv.sum())) * float(n_classes)

    base_p = np.clip(kappa_flip * r_c, p_min, p_max)
    base_sigma = sigma_0 + kappa_sigma * base_p

    if component == "noise_only":
        p_c = np.zeros_like(base_p)
        sigma_c = base_sigma
    elif component == "flip_only":
        p_c = base_p
        sigma_c = np.zeros_like(base_sigma)
    else:
        p_c = base_p
        sigma_c = base_sigma

    return ACAPolicy(
        class_counts=counts,
        r_c=r_c,
        p_c=p_c,
        sigma_c=sigma_c,
        component=component,
        tail_classes=tail_classes,
        kappa_flip=kappa_flip,
        p_min=p_min,
        p_max=p_max,
        sigma_0=sigma_0,
        kappa_sigma=kappa_sigma,
    )


def empirical_mutual_info(labels: np.ndarray, values: np.ndarray) -> float:
    """Compute discrete mutual information I(Y; V) in nats for guardrail auditing."""
    y = labels.astype(np.int64)
    v = np.round(values.astype(np.float64), 6)
    n = len(y)
    if n == 0:
        return 0.0
    uniq_y, y_inv = np.unique(y, return_inverse=True)
    uniq_v, v_inv = np.unique(v, return_inverse=True)
    if len(uniq_v) <= 1 or len(uniq_y) <= 1:
        return 0.0
    joint = np.zeros((len(uniq_y), len(uniq_v)), dtype=np.float64)
    np.add.at(joint, (y_inv, v_inv), 1.0)
    joint /= float(n)
    py = joint.sum(axis=1, keepdims=True)
    pv = joint.sum(axis=0, keepdims=True)
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / (py @ pv)[mask])))


def load_medmnist_arrays(
    dataset_name: str,
    size: int,
    root: Path | None = None,
) -> dict[str, np.ndarray]:
    """Load official MedMNIST+ splits strictly from local `.npz` files."""
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    if size not in (28, 224):
        raise ValueError(f"Unsupported size: {size}")
    data_root = Path(root) if root is not None else DEFAULT_MEDMNIST_ROOT
    spec = DATASET_SPECS[dataset_name]
    fname = spec["file_28"] if size == 28 else spec["file_224"]
    path = data_root / fname
    if not path.is_file():
        raise FileNotFoundError(
            f"MedMNIST+ archive missing: {path}. Run `python3 scripts/download_data.py --data-root {data_root}` first."
        )
    z = np.load(path)
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        imgs = z[f"{split}_images"]
        if imgs.ndim == 3:
            imgs = imgs[..., None]
        out[f"{split}_images"] = imgs
        out[f"{split}_labels"] = z[f"{split}_labels"].reshape(-1).astype(np.int64)
    return out


def subsample_train_imbalance(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    n_classes: int,
    target_rho: float | None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample head classes on the TRAINING split only to hit target imbalance ratio rho."""
    if target_rho is None:
        return train_images, train_labels
    counts = np.bincount(train_labels, minlength=n_classes)
    min_count = int(counts[counts > 0].min())
    max_allowed = max(min_count, int(round(min_count * float(target_rho))))
    rng = np.random.default_rng(seed)
    keep_idx: list[np.ndarray] = []
    for c in range(n_classes):
        idx = np.where(train_labels == c)[0]
        if len(idx) > max_allowed:
            idx = rng.choice(idx, size=max_allowed, replace=False)
        keep_idx.append(idx)
    sel = np.sort(np.concatenate(keep_idx))
    return train_images[sel], train_labels[sel]


def build_arm_strength_vectors(
    arm: str,
    train_labels: np.ndarray,
    policy: ACAPolicy,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample (p_i, sigma_i) vectors for a given arm at epoch start."""
    n = len(train_labels)
    if arm == "W":
        return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    if arm == "I":
        return (
            policy.p_c[train_labels].astype(np.float32),
            policy.sigma_c[train_labels].astype(np.float32),
        )
    if arm == "P":
        p_vec = policy.p_c[train_labels].astype(np.float32)
        s_vec = policy.sigma_c[train_labels].astype(np.float32)
        perm = (rng or np.random.default_rng()).permutation(n)
        return p_vec[perm], s_vec[perm]
    if arm == "U_mean":
        pm, sm = policy.mean_strength
        return np.full(n, pm, dtype=np.float32), np.full(n, sm, dtype=np.float32)
    if arm == "U_tail":
        pt, st = policy.tail_strength
        return np.full(n, pt, dtype=np.float32), np.full(n, st, dtype=np.float32)
    raise ValueError(f"Unknown arm: {arm}")


def gpu_augment_batch(
    x_01: torch.Tensor,
    p_flip: torch.Tensor,
    sigma_noise: torch.Tensor,
) -> torch.Tensor:
    """Apply per-sample horizontal flip + additive Gaussian noise on GPU in [0, 1] pixel space."""
    out = x_01
    if torch.any(p_flip > 0):
        flip_mask = (torch.rand(x_01.size(0), device=x_01.device) < p_flip).view(-1, 1, 1, 1)
        out = torch.where(flip_mask, torch.flip(out, dims=[3]), out)
    if torch.any(sigma_noise > 0):
        noise = torch.randn_like(out) * sigma_noise.view(-1, 1, 1, 1)
        out = torch.clamp(out + noise, 0.0, 1.0)
    return out
