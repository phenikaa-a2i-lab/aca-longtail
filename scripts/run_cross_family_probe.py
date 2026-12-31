"""Critical control C2: is NCA's safety-gate pass merely in-distribution invariance?

For each cell x seed: train collapsed Arm I, then build
  clean_ft_05 : pure clean fine-tuning (0.5x lr cosine, eff_ep)  [reference: shortcut still present]
  nca_2.0     : NCA trained on the cell's OWN perturbation family with s ~ U(0, s_max)
Probe both models with the non-tail softmax probe G under FOUR perturbation families:
  gaussian, speckle, poisson (i.i.d. high-frequency) and corr_gaussian (spatially correlated, unseen by NCA),
each at levels s_max_family x (0.25, 0.5, 1.0, 1.5, 2.0):
  in-band   = levels <= 1.0 x s_max  (gate band)
  out-band  = levels 1.5x and 2.0x s_max (beyond anything NCA saw)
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

from aca_data import DATASET_SPECS, load_medmnist_arrays
from hiss_extensions import gpu_perturb_batch
from run_clean_ft_control import finetune
from run_hiss_review_controls import _run_nca_lambda, train_arm_i
from aca_probes import compute_classification_metrics, predict_logits

OUT_DIR = Path("/home/trangmx/Research/projects/aca-longtail/experiments_real/results_hiss_controls")
FAMILY_SMAX = {"gaussian": 0.12, "speckle": 0.20, "poisson": 0.15, "corr_gaussian": 0.12}
MULTS = (0.25, 0.5, 1.0, 1.5, 2.0)


def _gauss_kernel(device: torch.device, sigma: float = 2.0, k: int = 9) -> torch.Tensor:
    ax = torch.arange(k, device=device, dtype=torch.float32) - (k - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).view(1, 1, k, k)


def perturb(x: torch.Tensor, mode: str, s: float, gen: torch.Generator, kern: torch.Tensor) -> torch.Tensor:
    if mode in ("gaussian", "speckle", "poisson"):
        z = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
        st = torch.full((x.size(0),), float(s), device=x.device, dtype=x.dtype)
        return gpu_perturb_batch(x, z, st, perturb_mode=mode, gen=gen)
    if mode == "corr_gaussian":
        eps = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)
        c = eps.size(1)
        eps = F.conv2d(eps, kern.expand(c, 1, -1, -1), padding=kern.size(-1) // 2, groups=c)
        eps = eps / eps.flatten(1).std(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
        return torch.clamp(x + s * eps.to(x.dtype), 0.0, 1.0)
    raise ValueError(mode)


@torch.no_grad()
def probe_family(model: nn.Module, x_te: torch.Tensor, te_labels: np.ndarray, tail: tuple[int, ...],
                 device: torch.device, mode: str, levels: list[float], kern: torch.Tensor, n_mc: int = 3) -> dict[str, float]:
    model.eval()
    mask = ~np.isin(te_labels, list(tail))
    xs = x_te[torch.from_numpy(mask).to(x_te.device)]
    tidx = list(tail)

    def tail_mass(s: float, seed: int) -> np.ndarray:
        gen = torch.Generator(device=device); gen.manual_seed(seed)
        out = []
        for i in range(0, xs.size(0), 256):
            xb = xs[i : i + 256].float() / 255.0
            if s > 0:
                xb = perturb(xb, mode, s, gen, kern)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = model(xb)
            out.append(torch.softmax(lg.float(), 1)[:, tidx].sum(1).cpu().numpy())
        return np.concatenate(out)

    base = tail_mass(0.0, 0)
    res = {}
    for j, s in enumerate(levels):
        d = [float(np.mean(tail_mass(s, 7000 + 131 * mc + 17 * j) - base)) for mc in range(n_mc)]
        res[f"{s:.3f}"] = round(float(np.mean(d)), 5)
    return res


def summarize_probe(curve: dict[str, float], smax: float) -> dict[str, float]:
    inb = [abs(v) for k, v in curve.items() if float(k) <= smax + 1e-9]
    outb = [abs(v) for k, v in curve.items() if float(k) > smax + 1e-9]
    return {"max_in_band": round(max(inb), 5), "max_out_band": round(max(outb), 5)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    kern = _gauss_kernel(device)
    specs = [
        # tag, ds, train_mode, comp, s0, ks, ep, bs, lr, eff, nca_smax
        ("derma224_gauss", "dermamnist", "gaussian", "both", 0.01, 0.05, 10, 128, 3e-4, 5, 0.12),
        ("breast224_gauss", "breastmnist", "gaussian", "both", 0.01, 0.05, 12, 64, 3e-4, 10, 0.12),
        ("breast224_speckle", "breastmnist", "speckle", "noise_only", 0.02, 0.15, 12, 64, 3e-4, 10, 0.20),
        ("pneu224_poisson", "pneumoniamnist", "poisson", "noise_only", 0.01, 0.12, 10, 128, 3e-4, 5, 0.15),
    ]
    families = list(FAMILY_SMAX.keys())
    all_runs: dict[str, list[dict[str, Any]]] = {}
    cache: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.time()

    for tag, ds, tmode, comp, s0, ks, ep, bs, lr, eff, nsmax in specs:
        if ds not in cache:
            cache.clear(); cache[ds] = load_medmnist_arrays(ds, 224)
        tail = tuple(DATASET_SPECS[ds]["tail_classes"])
        all_runs[tag] = []
        for seed in (42, 43, 44):
            base, pol, crit, x_tr, y_tr, tr_lbl, x_te, te_lbl = train_arm_i(ds, tmode, comp, s0, ks, ep, bs, lr, seed, device, cache[ds])
            m_clean, _ = finetune(base, x_tr, y_tr, tr_lbl, pol, crit, lr, 0.5, eff, bs, device, tmode, "clean", True)
            m_nca, _ = _run_nca_lambda(base, x_tr, y_tr, len(tr_lbl), crit, lr, bs, eff, device, tmode, nsmax, 2.0)
            rec: dict[str, Any] = {"seed": seed, "train_mode": tmode}
            for name, mdl in (("clean_ft_05", m_clean), ("nca_2.0", m_nca)):
                lg = predict_logits(mdl, x_te, device, batch_size=256)
                cm = compute_classification_metrics(torch.softmax(torch.from_numpy(lg), 1).numpy(), te_lbl, tail)
                fam_res = {}
                for fam in families:
                    smax = FAMILY_SMAX[fam]
                    curve = probe_family(mdl, x_te, te_lbl, tail, device, fam, [round(m * smax, 4) for m in MULTS], kern)
                    fam_res[fam] = {"curve": curve, **summarize_probe(curve, smax)}
                rec[name] = {"tail_recall": cm["tail_macro_recall"], "macro_auc": cm["macro_auc"], "probes": fam_res}
            all_runs[tag].append(rec)
            del base, m_clean, m_nca
            torch.cuda.empty_cache()
            line = f"[{tag} s{seed}] "
            for name in ("clean_ft_05", "nca_2.0"):
                line += f"{name}(rec={rec[name]['tail_recall']:.3f}): " + ", ".join(
                    f"{f[:5]} in={rec[name]['probes'][f]['max_in_band']:.3f}/out={rec[name]['probes'][f]['max_out_band']:.3f}" for f in families
                ) + " || "
            print(line, flush=True)

    summary: dict[str, Any] = {}
    for tag, rr in all_runs.items():
        summary[tag] = {"train_mode": rr[0]["train_mode"]}
        for name in ("clean_ft_05", "nca_2.0"):
            summary[tag][name] = {"tail_recall_mean": round(float(np.mean([r[name]["tail_recall"] for r in rr])), 4)}
            for fam in families:
                ins = [r[name]["probes"][fam]["max_in_band"] for r in rr]
                outs = [r[name]["probes"][fam]["max_out_band"] for r in rr]
                summary[tag][name][fam] = {
                    "in_band_mean": round(float(np.mean(ins)), 4), "in_band_pass": int(sum(v <= 0.10 for v in ins)),
                    "out_band_mean": round(float(np.mean(outs)), 4), "out_band_pass": int(sum(v <= 0.10 for v in outs)),
                }
    (OUT_DIR / "cross_family_probe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT_DIR / "cross_family_probe_runs.json").write_text(json.dumps(all_runs, indent=1) + "\n")
    print(f"DONE in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
