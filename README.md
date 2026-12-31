# Auditing and Remediating Augmentation-Induced Shortcuts in Long-Tailed Medical Image Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

Official codebase for the manuscript:

> **Auditing and Remediating Augmentation-Induced Shortcuts in Long-Tailed Medical Image Classification**  
> **Hoa Ngoc Nguyen**¹ and **Trang Xuan Mai**²\*  
> ¹ Center for Training and Healthcare Direction, Nghe An Friendship General Hospital, Nghe An, Vietnam (`nguyen.ngochoa.47s@kyoto-u.jp`)  
> ² Applied AI Lab, Phenikaa School of Computing, Phenikaa University, Hanoi, 12116, Vietnam (`trang.maixuan@phenikaa-uni.edu.vn`)  

---

## Key Findings (378 Primary + 57 Control Base MedMNIST+ GPU Runs Across CNNs & ViT-B/16)

| Finding | Core Quantitative Result |
| :--- | :--- |
| **Architecture-Agnostic Noise Collapse** | Frequency-indexed pixel noise collapses clean minority-class recall from **0.627–0.786** ($W$) to **0.000–0.085** ($I$) across SmallCNN, ResNet-18, ResNet-50, **ViT-B/16** ($S_{\mathrm{tail}}=+0.798$, $p_{\mathrm{Holm}}\le 0.0025$), and Balanced Softmax. |
| **Severe Clinical Misrouting** | On `DermaMNIST-224` (ResNet-18, WCE, $\kappa_\sigma=0.05$), Arm $I$ routes **99.8%** (mean over 5 seeds, range 99.5–100%) of all 2,005 clean test scans into benign melanocytic nevi (`nv`), missing **99.3% of melanomas** (`0.007` recall) and **99.8% of basal cell carcinomas** (`0.002` recall). |
| **Mechanistic Perturbation Taxonomy** | High-frequency pixel noise (**Gaussian**, **speckle-like multiplicative**, **Poisson-like signal-dependent**) causes complete recall collapse (`0.000` recall). Low-frequency/variance-preserving transforms (**horizontal flip** even on canonical CXR; **global brightness/contrast jitter**) cause **zero collapse** ($p_{\mathrm{Holm}} \ge 0.869$). |
| **Dormant Shortcut Surviving Clean Fine-Tuning** | Post-training clean fine-tuning restores clean recall on pretrained 224×224 models while leaving backbone noise detectors active: decaying Late Annealing passes $|G|\le 0.10$ in **4/30** extension and **0/12** matched-budget runs, truly noise-free ($\sigma\equiv 0$) fine-tuning fails in **31/36** runs across three budgets, and frozen-backbone cRT fails in **12/12** runs. |
| **Consistency-Regularized Remediation via NCA ($\lambda_{\mathrm{nc}}=2.0$)** | Noise-Consistency Clean Annealing restores clean recall and `Sens@90%Spec`, improves calibration (**ECE 0.015–0.089**, 1.7–4.5× below Clean $W$ on DermaMNIST), passes the $|G(\sigma)|\le 0.10$ gate across **100% (27/27) of pretrained 224×224 runs** ($\max|G|=0.001$–$0.042$), and transfers across untrained i.i.d. noise families in-band (**35/36**), while out-of-band ($1.5\times$–$2.0\times$, **22/36**) and correlated-noise probes define its operating boundary. |

---

## Repository Structure

```text
aca-longtail-release/
├── scripts/
│   ├── download_data.py                # Download official MedMNIST+ 28x28 & 224x224 archives
│   ├── train_aca_benchmark.py          # Core 297-run double-control GPU benchmark
│   ├── hiss_extensions.py              # 81-run extension suite (NCA, ViT-B/16, RN-50, Speckle/Poisson/Photo)
│   ├── run_hiss_review_controls.py     # Matched-budget LA control & lambda_nc sensitivity sweep
│   ├── run_clean_ft_control.py         # Pure clean fine-tuning (sigma=0) & frozen cRT controls
│   ├── run_cross_family_probe.py       # Cross-family & out-of-band NCA generalization probes
│   ├── run_cuda_randaugment_control.py # Multi-operation composite pipeline (CUDA-style) control
│   ├── aggregate_results.py            # Core paired bootstrap CIs + Holm-Bonferroni correction
│   ├── aggregate_hiss.py               # Extension aggregation + clinical calibration (ECE, Brier, Sens@90%Spec)
│   ├── generate_hiss_pipeline_fig.py   # Reproduce Figure 1 (Clinical CAD Audit & Remediation Pipeline)
│   └── generate_hiss_figures.py        # Reproduce Figures 2-5 (vector PDF + 300-DPI PNG)
├── src/
│   ├── aca_data.py                     # Real MedMNIST+ loader, ACA policy, MI audit, arms W/I/P/U
│   ├── aca_models.py                   # SmallCNN, Pretrained ResNet-18/50, ViT-B/16, WCE / Balanced Softmax
│   └── aca_probes.py                   # Softmax probe G(sigma), oracle probe, cRT, bias refit
├── CITATION.bib
├── LICENSE
└── requirements.txt
```

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Citation

If you use this codebase, the double-control protocol, the softmax noise probe $G(\sigma)$, or Noise-Consistency Clean Annealing (NCA), please cite [CITATION.bib](CITATION.bib):

```bibtex
@article{nguyen2026aca_hiss,
  title   = {Auditing and Remediating Augmentation-Induced Shortcuts in Long-Tailed Medical Image Classification},
  author  = {Nguyen, Hoa Ngoc and Mai, Trang Xuan},
  journal = {Health Information Science and Systems},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT License (see [LICENSE](LICENSE)). All MedMNIST / MedMNIST+ datasets remain subject to their respective original Creative Commons licenses.
