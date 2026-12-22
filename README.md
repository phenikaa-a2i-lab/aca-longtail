# Double-Control Causal Attribution for Long-Tailed Medical Image Classification

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)

Official reproducibility codebase for the manuscript:

> **Why Class-Dependent Noise Augmentation Breaks Rare-Disease Detection: A Double-Control Causal Study on Medical Images**  
> **Trang Xuan Mai**¹ and **Hoa Ngoc Nguyen**²\*  
> ¹ Applied AI Lab, Phenikaa School of Computing, Phenikaa University, Hanoi, 12116, Vietnam (`trang.maixuan@phenikaa-uni.edu.vn`)  
> ² Center for Training and Healthcare Direction, Nghe An Friendship General Hospital, Nghe An, Vietnam (`nguyen.ngochoa.47s@kyoto-u.jp`)  
> *Submitted to Computers, Materials & Continua (Tech Science Press), 2026.*

![Graphical Abstract](assets/graphical_abstract.png)

---

## Key Findings (297 Real MedMNIST+ Runs Across 21 Experimental Cells)

| Finding | Core Quantitative Result |
| :--- | :--- |
| **Universal Noise-Shortcut Collapse** | Frequency-indexed Gaussian noise collapses clean tail macro-recall from **0.627–0.786** ($W$) to **0.000–0.085** ($I$) and drops Macro-AUC toward chance (**0.209–0.669**) across 28$\times$28 scratch CNNs, 224$\times$224 ImageNet-pretrained ResNet-18, and Balanced Softmax. |
| **Severe Clinical Misrouting** | On `DermaMNIST-224` (WCE, $\kappa_\sigma=0.05$), Arm $I$ routes **99.7%** of all 2,005 clean test scans into benign melanocytic nevi (`nv`, lowest-noise class), missing **99.3% of melanomas** (`0.007` recall) and **99.8% of basal cell carcinomas** (`0.002` recall). |
| **Exact Component Split** | **Flip-Only ($\sigma \equiv 0$)** causes **zero collapse** on every dataset (`DermaMNIST-224`: `0.762` vs. `0.737`, $p_{\mathrm{Holm}}=1.000$; canonically oriented `PneumoniaMNIST-224`: `0.748` vs. `0.746`). **Noise-Only** accounts for **100%** of the failure. |
| **Step-Function Noise Detector** | Non-tail softmax probe $G(\sigma)$ exposes a sharp threshold jump (**$+0.95$ to $+1.00$**) tracking the exact training band $[\sigma_{\mathrm{head}}, \sigma_{\mathrm{tail}}]$, corroborated by $+0.88$ to $+1.00$ oracle noise-injection recovery. |
| **Dormant Post-Annealing Trap** | Five epochs of clean late annealing restore clean tail recall on pretrained 224$\times$224 models (`0.770` vs. `0.737` baseline on `DermaMNIST-224`), yet a hidden noise shortcut persists silently (**$G(0.08) = +0.57$ to $+1.00$**). |

---

## Repository Structure

```text
aca-longtail-release/
├── assets/
│   └── graphical_abstract.png          # 300-DPI graphical abstract
├── results/
│   ├── summary_tables.json             # Aggregated stats (297 runs, 2,000-resample paired bootstrap)
│   └── summary_report.md               # Markdown summary table across all 21 cells
├── scripts/
│   ├── download_data.py                # Download official MedMNIST+ 28x28 & 224x224 archives
│   ├── train_aca_benchmark.py          # Full 297-run GPU benchmark & single-cell runner
│   ├── aggregate_results.py            # Paired bootstrap CIs + Holm-Bonferroni correction
│   ├── generate_paper_figures.py       # Reproduce Figures 1-4 (PDF + 300-DPI PNG)
│   └── generate_graphical_abstract.py  # Reproduce the Graphical Abstract (PNG/PDF/TIFF)
├── src/
│   ├── aca_data.py                     # Real MedMNIST+ loader, ACA policy, MI audit, arms W/I/P/U
│   ├── aca_models.py                   # SmallCNN, Pretrained ResNet-18/50, WCE / Balanced Softmax
│   └── aca_probes.py                   # Softmax probe G(sigma), oracle probe, cRT, bias refit
├── tests/
│   └── test_aca_pipeline.py            # Standalone unit tests (zero external downloads required)
├── CITATION.bib
├── LICENSE
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Installation (Standalone Unit Tests)
Runs immediately without downloading datasets:
```bash
pytest -q
```

### 3. Reproduce All Paper Figures & Graphical Abstract (5 Seconds)
Uses the included verified `results/summary_tables.json` from all 297 runs:
```bash
python3 scripts/generate_paper_figures.py --summary results/summary_tables.json --out-dir figures/
python3 scripts/generate_graphical_abstract.py --summary results/summary_tables.json --out-dir figures/
```

### 4. Re-Run the Full Real MedMNIST+ GPU Benchmark (297 Runs)
Download official MedMNIST+ datasets (`DermaMNIST`, `PneumoniaMNIST`, `BreastMNIST` at `28` and `224`) into `./data/medmnist`:
```bash
python3 scripts/download_data.py --data-root ./data/medmnist
```
Run a fast 2-job smoke check, a filtered subset, or the full 297-run campaign (approximately 2.2 hours on an NVIDIA RTX 8000 / A100 GPU with FP16 AMP):
```bash
# Fast smoke check
python3 scripts/train_aca_benchmark.py --data-root ./data/medmnist --out-dir ./results_repro --smoke

# Full 297-run benchmark (resumable with --skip-existing)
python3 scripts/train_aca_benchmark.py --data-root ./data/medmnist --out-dir ./results_repro --skip-existing

# Aggregate paired bootstrap 95% CIs and Holm-Bonferroni p-values
python3 scripts/aggregate_results.py --data-root ./data/medmnist --results-dir ./results_repro
```

---

## Citation

If you use this codebase, the double-control attribution protocol, or the softmax noise probe $G(\sigma)$ in your research, please cite [CITATION.bib](CITATION.bib):

```bibtex
@article{mai2026aca_double_control,
  title   = {Why Class-Dependent Noise Augmentation Breaks Rare-Disease Detection: A Double-Control Causal Study on Medical Images},
  author  = {Mai, Trang Xuan and Nguyen, Hoa Ngoc},
  journal = {Computers, Materials \& Continua},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the [MIT License](LICENSE). All MedMNIST / MedMNIST+ datasets remain subject to their respective original Creative Commons licenses.
