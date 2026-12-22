"""GPU-accelerated MedMNIST+ Double-Control Causal Attribution benchmark runner.

Runs strictly on official MedMNIST+ datasets (DermaMNIST, PneumoniaMNIST, BreastMNIST
at 28x28 and 224x224) with SmallCNN (28x28) and ImageNet-pretrained ResNet-18 (224x224).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.aca_data import (
    DATASET_SPECS,
    DEFAULT_MEDMNIST_ROOT,
    build_aca_policy,
    build_arm_strength_vectors,
    empirical_mutual_info,
    gpu_augment_batch,
    load_medmnist_arrays,
    subsample_train_imbalance,
)
from src.aca_models import DEFAULT_PRETRAINED_DIR, LongTailLoss, build_model
from src.aca_probes import (
    compute_classification_metrics,
    predict_logits,
    run_frozen_clean_crt,
    run_oracle_tail_noise_probe,
    run_posthoc_bias_refit,
    run_softmax_noise_probe_G,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_nchw_uint8(imgs_nhwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(imgs_nhwc.transpose(0, 3, 1, 2)))


def train_single_run(
    *,
    dataset_name: str,
    size: int,
    arch: str,
    loss_name: str,
    arm: str,
    component: str,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    target_rho: float | None = None,
    kappa_flip: float = 0.5,
    p_min: float = 0.05,
    p_max: float = 0.90,
    sigma_0: float = 0.01,
    kappa_sigma: float = 0.05,
    run_reversibility: bool = True,
    anneal_epochs: int = 5,
    use_pretrained: bool = True,
    data_root: Path | None = None,
    pretrained_dir: Path | None = None,
    device: torch.device | None = None,
    cached_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    set_all_seeds(seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = DATASET_SPECS[dataset_name]
    n_classes = int(spec["n_classes"])
    tail_classes = tuple(spec["tail_classes"])

    arrs = cached_arrays if cached_arrays is not None else load_medmnist_arrays(dataset_name, size, root=data_root)
    tr_imgs, tr_labels = subsample_train_imbalance(
        arrs["train_images"], arrs["train_labels"], n_classes, target_rho, seed=seed
    )
    va_imgs, va_labels = arrs["val_images"], arrs["val_labels"]
    te_imgs, te_labels = arrs["test_images"], arrs["test_labels"]

    policy = build_aca_policy(
        tr_labels,
        n_classes,
        tail_classes,
        component=component,
        kappa_flip=kappa_flip,
        p_min=p_min,
        p_max=p_max,
        sigma_0=sigma_0,
        kappa_sigma=kappa_sigma,
    )

    x_tr = _to_nchw_uint8(tr_imgs)
    y_tr = torch.from_numpy(tr_labels.astype(np.int64))
    x_va = _to_nchw_uint8(va_imgs).to(dev)
    x_te = _to_nchw_uint8(te_imgs).to(dev)
    if dev.type == "cuda" and x_tr.numel() <= 1_200_000_000:
        x_tr = x_tr.to(dev)
        y_tr = y_tr.to(dev)

    model = build_model(
        arch,
        in_channels=int(spec["channels"]),
        n_classes=n_classes,
        use_pretrained=use_pretrained,
        pretrained_dir=pretrained_dir,
    ).to(dev)
    criterion = LongTailLoss(loss_name, policy.class_counts, policy.r_c).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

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
            xb = x_tr[idx].to(dev, non_blocking=True).float() / 255.0
            yb = y_tr[idx].to(dev, non_blocking=True)
            pb = p_vec[idx].to(dev, non_blocking=True)
            sb = s_vec[idx].to(dev, non_blocking=True)

            xb_aug = gpu_augment_batch(xb, pb, sb)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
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
            val_lg = predict_logits(model, x_va, dev, batch_size=max(256, batch_size))
            val_pr = torch.softmax(torch.from_numpy(val_lg), dim=1).numpy()
            val_m = compute_classification_metrics(val_pr, va_labels, tail_classes)
            if val_m["macro_auc"] > best_val_auc:
                best_val_auc = val_m["macro_auc"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    val_logits = predict_logits(model, x_va, dev, batch_size=256)
    test_logits = predict_logits(model, x_te, dev, batch_size=256)
    test_probs = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    clean_metrics = compute_classification_metrics(test_probs, te_labels, tail_classes)

    train_logits = predict_logits(model, x_tr, dev, batch_size=256)
    train_probs = torch.softmax(torch.from_numpy(train_logits), dim=1).numpy()
    train_clean_metrics = compute_classification_metrics(train_probs, tr_labels, tail_classes)

    probe_G = run_softmax_noise_probe_G(model, x_te, te_labels, tail_classes, dev, n_mc=2)
    oracle_probe = run_oracle_tail_noise_probe(model, x_te, te_labels, tail_classes, policy.sigma_c, dev, n_mc=2)
    bias_refit_metrics = run_posthoc_bias_refit(val_logits, va_labels, test_logits, te_labels, tail_classes)

    reversibility: dict[str, Any] = {}
    if run_reversibility and arm == "I":
        reversibility["frozen_clean_crt"] = run_frozen_clean_crt(
            model, x_tr, tr_labels, x_te, te_labels, tail_classes, dev, epochs=15
        )
        anneal_model = copy.deepcopy(model).to(dev)
        opt_a = torch.optim.AdamW(anneal_model.parameters(), lr=lr * 0.25, weight_decay=1e-4)
        scaler_a = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
        p_base, s_base = build_arm_strength_vectors("I", tr_labels, policy)
        p_t = torch.from_numpy(p_base).to(x_tr.device)
        s_t = torch.from_numpy(s_base).to(x_tr.device)
        for a_ep in range(1, anneal_epochs + 1):
            anneal_model.train()
            frac = max(0.0, 1.0 - (a_ep / float(anneal_epochs)))
            order = torch.randperm(n_train, device=x_tr.device)
            for i in range(0, n_train, batch_size):
                idx = order[i : i + batch_size]
                xb = x_tr[idx].to(dev, non_blocking=True).float() / 255.0
                yb = y_tr[idx].to(dev, non_blocking=True)
                pb = p_t[idx].to(dev, non_blocking=True) * frac
                sb = s_t[idx].to(dev, non_blocking=True) * frac
                xb_aug = gpu_augment_batch(xb, pb, sb)
                opt_a.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(dev.type == "cuda"), dtype=torch.float16):
                    loss = criterion(anneal_model(xb_aug), yb)
                if torch.isfinite(loss):
                    scaler_a.scale(loss).backward()
                    scaler_a.unscale_(opt_a)
                    nn.utils.clip_grad_norm_(anneal_model.parameters(), 1.0)
                    scaler_a.step(opt_a)
                    scaler_a.update()
        an_lg = predict_logits(anneal_model, x_te, dev, batch_size=256)
        an_pr = torch.softmax(torch.from_numpy(an_lg), dim=1).numpy()
        reversibility["late_annealing"] = compute_classification_metrics(an_pr, te_labels, tail_classes)
        reversibility["late_annealing_probe_G"] = run_softmax_noise_probe_G(
            anneal_model, x_te, te_labels, tail_classes, dev, n_mc=2
        )

    elapsed = round(time.time() - t0, 2)
    return {
        "meta": {
            "dataset": dataset_name,
            "size": size,
            "arch": arch,
            "loss": loss_name,
            "arm": arm,
            "component": component,
            "target_rho": target_rho if target_rho is not None else "native",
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
        "clean_train_tail_macro_recall": train_clean_metrics["tail_macro_recall"],
        "tail_memorization_gap": round(
            train_clean_metrics["tail_macro_recall"] - clean_metrics["tail_macro_recall"], 5
        ),
        "probe_G_softmax": probe_G,
        "oracle_tail_noise_probe": oracle_probe,
        "posthoc_bias_refit": bias_refit_metrics,
        "reversibility": reversibility,
        "test_preds": test_probs.argmax(axis=1).astype(int).tolist(),
    }


def build_campaign_grid() -> list[dict[str, Any]]:
    """Build the full 297-run MedMNIST+ double-control campaign grid across 21 cells."""
    jobs: list[dict[str, Any]] = []
    arms_core = ("W", "I", "P", "U_tail")

    for ds, sz, arch, ep, bs, lr in [
        ("dermamnist", 28, "small_cnn", 25, 128, 1e-3),
        ("dermamnist", 224, "resnet18", 10, 128, 3e-4),
    ]:
        for loss_name in ("weighted_ce", "balanced_softmax"):
            arm_list = ("W", "I", "P", "U_tail", "U_mean") if loss_name == "weighted_ce" else arms_core
            for arm in arm_list:
                for seed in (42, 43, 44, 45, 46):
                    jobs.append(dict(
                        cell=f"{ds}_{sz}_{arch}_{loss_name}_both_native_ks0.05",
                        dataset_name=ds, size=sz, arch=arch, loss_name=loss_name,
                        arm=arm, component="both", target_rho=None, kappa_sigma=0.05,
                        seed=seed, epochs=ep, batch_size=bs, lr=lr,
                    ))

        for comp in ("noise_only", "flip_only"):
            for arm in ("I", "P", "U_tail"):
                for seed in (42, 43, 44, 45, 46):
                    jobs.append(dict(
                        cell=f"{ds}_{sz}_{arch}_weighted_ce_{comp}_native_ks0.05",
                        dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                        arm=arm, component=comp, target_rho=None, kappa_sigma=0.05,
                        seed=seed, epochs=ep, batch_size=bs, lr=lr,
                    ))

        for arm in ("I", "P", "U_tail"):
            for seed in (42, 43, 44, 45, 46):
                jobs.append(dict(
                    cell=f"{ds}_{sz}_{arch}_weighted_ce_noise_only_native_ks0.20",
                    dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                    arm=arm, component="noise_only", target_rho=None, kappa_sigma=0.20,
                    seed=seed, epochs=ep, batch_size=bs, lr=lr,
                ))

    for arm in arms_core:
        for seed in (42, 43, 44):
            jobs.append(dict(
                cell="dermamnist_224_resnet18_weighted_ce_noise_only_rho20_ks0.20",
                dataset_name="dermamnist", size=224, arch="resnet18", loss_name="weighted_ce",
                arm=arm, component="noise_only", target_rho=20.0, kappa_sigma=0.20,
                seed=seed, epochs=10, batch_size=128, lr=3e-4,
            ))
            jobs.append(dict(
                cell="dermamnist_224_resnet18_unweighted_ce_noise_only_native_ks0.20",
                dataset_name="dermamnist", size=224, arch="resnet18", loss_name="unweighted_ce",
                arm=arm, component="noise_only", target_rho=None, kappa_sigma=0.20,
                seed=seed, epochs=10, batch_size=128, lr=3e-4,
            ))

    for ds, sz, arch, ep, bs, lr in [
        ("pneumoniamnist", 28, "small_cnn", 25, 128, 1e-3),
        ("pneumoniamnist", 224, "resnet18", 10, 128, 3e-4),
        ("breastmnist", 28, "small_cnn", 30, 64, 1e-3),
        ("breastmnist", 224, "resnet18", 12, 64, 3e-4),
    ]:
        for arm in arms_core:
            for seed in (42, 43, 44):
                jobs.append(dict(
                    cell=f"{ds}_{sz}_{arch}_weighted_ce_both_native_ks0.05",
                    dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                    arm=arm, component="both", target_rho=None, kappa_sigma=0.05,
                    seed=seed, epochs=ep, batch_size=bs, lr=lr,
                ))
        for arm in ("I", "P", "U_tail"):
            for seed in (42, 43, 44):
                jobs.append(dict(
                    cell=f"{ds}_{sz}_{arch}_weighted_ce_noise_only_native_ks0.20",
                    dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                    arm=arm, component="noise_only", target_rho=None, kappa_sigma=0.20,
                    seed=seed, epochs=ep, batch_size=bs, lr=lr,
                ))
        if ds == "pneumoniamnist" and sz == 224:
            for arm in ("I", "P", "U_tail"):
                for seed in (42, 43, 44):
                    jobs.append(dict(
                        cell="pneumoniamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05",
                        dataset_name=ds, size=sz, arch=arch, loss_name="weighted_ce",
                        arm=arm, component="flip_only", target_rho=None, kappa_sigma=0.05,
                        seed=seed, epochs=ep, batch_size=bs, lr=lr,
                    ))

    return jobs


def main() -> None:
    p = argparse.ArgumentParser(description="Run MedMNIST+ double-control attribution benchmark.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_MEDMNIST_ROOT)
    p.add_argument("--pretrained-dir", type=Path, default=DEFAULT_PRETRAINED_DIR)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results_repro")
    p.add_argument("--filter-cell", default="", help="Substring filter on cell name")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Run a fast 2-job smoke benchmark")
    args = p.parse_args()

    jobs = build_campaign_grid()
    if args.filter_cell:
        jobs = [j for j in jobs if args.filter_cell in j["cell"]]
    if args.smoke:
        jobs = [
            dict(
                cell="smoke_derma28", dataset_name="dermamnist", size=28, arch="small_cnn",
                loss_name="weighted_ce", arm="I", component="both", target_rho=None,
                kappa_sigma=0.05, seed=42, epochs=2, batch_size=128, lr=1e-3,
            ),
            dict(
                cell="smoke_derma224", dataset_name="dermamnist", size=224, arch="resnet18",
                loss_name="weighted_ce", arm="I", component="both", target_rho=None,
                kappa_sigma=0.05, seed=42, epochs=2, batch_size=64, lr=3e-4,
            ),
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {len(jobs)} jobs on device={device} -> {args.out_dir}", flush=True)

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
            array_cache[key] = load_medmnist_arrays(j["dataset_name"], j["size"], root=args.data_root)

        res = train_single_run(
            dataset_name=j["dataset_name"],
            size=j["size"],
            arch=j["arch"],
            loss_name=j["loss_name"],
            arm=j["arm"],
            component=j["component"],
            seed=j["seed"],
            epochs=j["epochs"],
            batch_size=j["batch_size"],
            lr=j["lr"],
            target_rho=j["target_rho"],
            kappa_sigma=j["kappa_sigma"],
            data_root=args.data_root,
            pretrained_dir=args.pretrained_dir,
            device=device,
            cached_arrays=array_cache[key],
        )
        out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        completed += 1
        cm = res["clean_test"]
        g08 = res["probe_G_softmax"].get("0.08", 0.0)
        print(
            f"[{idx:3d}/{len(jobs)}] {j['cell']} | {j['arm']:6s} s{j['seed']} | "
            f"tailRec={cm['tail_macro_recall']:.3f} mF1={cm['macro_f1']:.3f} mAUC={cm['macro_auc']:.3f} | "
            f"G(0.08)={g08:+.4f} MI={res['meta']['mi_sigma_mean']:.3f} ({res['meta']['elapsed_sec']:.1f}s)",
            flush=True,
        )

    print(
        f"DONE! completed={completed} skipped={skipped} total_wall={(time.time() - t_start)/60.0:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
