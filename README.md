# LMUNet — Landscape Metrics U‑Net

> Master's thesis project: predicting Neutral Landscape Model (NLM) metrics from landscape images using a U‑Net.

---

## Overview

LMUNet began as a Master's thesis exploring whether convolutional models (U‑Nets) can learn to predict 56 landscape metrics (`landscape → metrics`) that are commonly computed with R's `landscapemetrics` package. The repository contains the original R scripts and Python notebooks alongside **`inverse_experiments/`**, which extends the thesis in the **reverse and generative directions** (`metrics → exact landscape`, controllable landscape generation from `1–56` metrics, metric equifinality / blind-spot analysis, and zero-shot real satellite land-cover reconstruction).

---

## Beyond the Thesis: Inverse & Generative LMUNet (`v3`)

Full scientific writeup, debugging notes, and reproduction commands: **[`inverse_experiments/v3/RESULTS.md`](inverse_experiments/v3/RESULTS.md)**

- **One-Click Colab GPU Training:** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JonathanGehret/MasterThesisLMUNet/blob/inverse-v3/inverse_experiments/v3/LMUNet_Inverse_v3_Colab.ipynb) (`LMUNet_Inverse_v3_Colab.ipynb`)
- **Interactive Ecological Landscape Generator (Gradio UI):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/JonathanGehret/MasterThesisLMUNet/blob/inverse-v3/inverse_experiments/v3/LMUNet_Interactive_Generator_Colab.ipynb) (`LMUNet_Interactive_Generator_Colab.ipynb`)

### Headline Benchmarks

| Task / Dataset | Previous `v2` | **`v3` Result** | Details |
|---|---:|---:|---|
| `ForwardNet` (`5×5` → 56 metrics, $S_5 \times D_4$) | `R² = 0.9806` | **`R² = 0.9939+`**, **`R²(16) = 0.9994`** | 960× exact symmetry deduplication |
| **32×32** Exact Layout Recovery (n=100) | 86.5% / 82.5% | **100.0%** *(Exact16)* / **99.0%** *(pure neural)* | 0 shape errors |
| **64×64** Exact Layout Recovery (n=60) | 53.3% / 58.3% | **98.3%** *(Exact16)* / **96.7%** *(pure neural)* | 100% exact patch shapes |
| **128×128** Exact Layout Recovery (n=30) | 25.0% / 25.0% | **90.0%** *(Exact16 & pred pure neural!)* | **3.6× gain**, 100% exact shapes after Potts |
| **Zero-Shot Unseen NLMs** (`mosaic`, `GRF k=3`, `GRF k=5`) | — | **100% / 97.5–100% / 84–87.5%** | Trained only on `randomcluster_k5` |
| **Zero-Shot Real Satellite Land Cover** (Europe & USA) | — | **43.3% (Europe) / 60.0% (USA)** bit-exact | **94.4–98.5%** exact `5×5` windows, `Fwd R² = 0.995` |
| **Single-Metric Identifiability (`k=1`)** | — | **`contag` = 78.4% unique** (`cohesion` 62.0%) | Full 56-metric ranking & 16×16 blind-spot atlas |
| **R `landscapemetrics 2.2.1` Parity Audit** | — | **39 / 56 exact** | Remaining border/formula conventions documented |

### Key Figures

![Inverse v3 full benchmarks and 1-metric identifiability](inverse_experiments/out/fig_v3_benchmarks_and_identifiability.png)

![Zero-shot real satellite land-cover reconstruction](inverse_experiments/out/fig_real_satellite_reconstruction.png)

![Phase 3B metric blind-spot matrix](inverse_experiments/out/fig_blindspot_heatmap.png)

![Phase 3C verified-valid 32x32 landscape ensembles](inverse_experiments/out/fig_valid_ensembles_32x32.png)

---

## Quick start

1. Prerequisites
   - Python 3.8+ (virtual environment recommended)
   - R (required for NLM generation and metric calculation)
   - GPU or CPU: install PyTorch appropriate for your system (see https://pytorch.org for the correct install command)

2. Setup (example)
   - python -m venv .venv && source .venv/bin/activate
   - pip install -r requirements.txt

3. Data
   - Generate Neutral Landscape Models and metric labels using the R scripts in `Masterarbeit_R/`, or use your own dataset formatted as image folders with accompanying metric labels.
   - Update dataset paths in the notebooks or helper scripts before running experiments.

4. Run an experiment
   - Open `LMUnet_python/LMUNet_nice_original_working (1).ipynb` and follow the cells for data loading, training, and evaluation.

## Repository layout (selected)

- `Masterarbeit_R/` — R scripts for NLM generation and metric calculations
- `LMUnet_python/` — Python modules and notebooks (training, losses, optimization, visualization)
- `LMUnet_python/older versions/` — legacy copies and alternate experiment files

## Notable files

- `Masterarbeit_R/generate_landscapes_calculate_metrics.R` — generate NLMs and compute metrics
- `Masterarbeit_R/generate_landscapes_functions.R` — helper functions for NLM generation
- `LMUnet_python/LMUnet_Imports.py` — shared imports and helpers
- `LMUnet_python/LMUnet_custom_loss_functions.py` — NaN-aware loss functions
- `LMUnet_python/LMUnet_graph_operations (4).py` — visualization helpers
- `LMUnet_python/LMUnet_optimize_one_landscape (5).py` — optimization experiments
- `LMUnet_python/*.ipynb` — experiment notebooks (data management, metrics, inference, landscape generation)

## Data and reproducibility

- This repository does not include large raw datasets by default. Expect to supply or generate training data (images + metric labels).
- For a minimal reproduce run, generate a small set of landscapes via the `Masterarbeit_R/` scripts and point the notebooks at that data.

## Notes

- `requirements.txt` is included; install with `pip install -r requirements.txt` and install PyTorch separately to match your CUDA/CPU configuration.
- No license file is included in the repository.
- There are legacy/duplicate files stored in `older versions/` and similar backups.

## Contact

Author: Jonathan Gehret

---

(End of README)
