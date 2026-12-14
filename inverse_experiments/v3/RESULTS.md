# LMUNet Inverse v3 — Complete Findings, Benchmarks & Reference

This document consolidates all experiments, architectural upgrades, diagnostic discoveries, and benchmarks on branch `inverse-v3` across **Phases 0–4** (GitHub Issues [#1](https://github.com/JonathanGehret/MasterThesisLMUNet/issues/1)–[#9](https://github.com/JonathanGehret/MasterThesisLMUNet/issues/9)).

---

## 1. Executive Summary

| Milestone | v2 Baseline | **v3 Result** | Where |
|---|---:|---:|---|
| `ForwardNet` (`5×5` → 56 metrics) | `R² = 0.9806` (`med 0.9946`) | **`R² = 0.9939+`**, **`R²(16) = 0.9994`** | `v3/train_forward_v3.py` |
| **32×32** Exact Layout (n=100) | 86.5% / 82.5% *(exact / pred)* | **100.0%** *(Exact16)* / **99.0%** *(pure neural)* | `out/eval32_v3_full.json` |
| **64×64** Exact Layout (n=60) | 53.3% / 58.3% | **98.3%** *(Exact16)* / **96.7%** *(pure neural)* | `out/eval64_v3_full.json` |
| **128×128** Exact Layout (n=30) | 25.0% / 25.0% | **90.0%** *(Exact16 & pred pure neural!)* | `out/eval128_v3_full.json` |
| **128×128** Patch Shapes Exact | — | **100.0% (30/30)** after Potts MAP | `out/eval128_v3_full.json` |
| **Zero-Shot Unseen NLMs** (`mosaic`, `GRF k=3`, `GRF k=5`) | — | **100% / 97.5–100% / 84–87.5%** | `out/eval_xgen_32.json`, `64.json` |
| **Single Metric (`k=1`) Identifiability** | — | **`contag` = 78.4% unique** (`cohesion` 62.0%) | `out/phase3_identifiability.json` |
| **Controllable Generation (`k=1..56` + Gradients)** | — | Unified `MaskGITNetV3` (5 NLM families) | `out/maskgit_eval_v3.json` |
| **R `landscapemetrics 2.2.1` Parity Audit** | — | **39/56 exact**, remaining border conventions documented | `v3/r_parity_check.py` |

---

## 2. Step 0 Diagnostic Discoveries (Issue #2)

Script: `diag_step0.py` | Output: `out/diag_step0.json`

1. **No SNR wall on distant corner pairs:** Even ultra-weak disconnected-patch corner pairs carry a median **`1.06 sd`** signal across the 56 metrics.
2. **Only 16 of 56 metrics depend on disconnected-patch class identity:** The other 40 metrics depend strictly on patch outlines/shapes. The 16 label-identity metrics (`LABEL_METRICS` in `v3/symmetry.py`) are:
   `ai, condent, contag, ent, iji, joinent, msidi, msiei, mutinf, pr, prd, relmutinf, shdi, shei, sidi, siei`.
3. **Exact $S_5 \times D_4$ symmetry ($960\times$ redundancy):** All 56 `lsm_l_*` metrics are bit-exact invariant (`max diff < 6e-14`) under class permutations ($S_5$, $120\times$) and `5×5` rotations/reflections ($D_4$, $8\times$).
4. **Hardness peak:** Fragmentation and weak corner pairs peak at `p ∈ [0.20, 0.40]` — motivating 50% hard-regime oversampling (`--hard-frac 0.5`) during training while keeping test sets strictly uniform `p ∈ [0.10, 0.60]`.

---

## 3. Phases 1, 2A & 2B — Exact 128×128 Inversion (Issues #3, #4, #5)

### Architecture & Key Upgrades
- **`ForwardNetV3` (`v3/models_v3.py`, `v3/train_forward_v3.py`):** 8-block Pre-Norm ResMLP (`width=512`, `4.35M` params) operating on deduplicated $S_5 \times D_4$ canonical `5×5` windows with $3\times$ loss weight on the 16 label metrics (`Huber delta=0.15`, `bs=2048`).
- **`InverseNetV3` (`v3/models_v3.py`, `v3/train_inverse_v3.py`):** Multi-scale GroupNorm Residual U-Net (`base_c=128`, `18.8M` params) predicting 40 pairwise same-class affinities, trained with **calibrated distance/boundary-weighted BCE** (`focal_gamma=0.0`, `boundary_boost=2.0`) + exact 8-way $D_4$ augmentation + 8× $D_4$ TTA at inference.
- **Phase 2A Decoder (`v3/decoder_v3.py` — `decode_potts_map`):** Joint 5-class Potts MAP log-odds correlation clustering via OR-Tools CP-SAT + weighted Tabu, guarded by an exact pixel-level Potts log-odds energy comparison against `decode_avg` + fast monotonic ICM refinement for large `128×128` patch graphs (500+ patches).
- **Phase 2B Refiners (`v3/models_v3.py`, `v3/decoder_v3.py`):**
  - **Path B (Pure Neural):** `ResidualRefinerV3` (`9.15M` params, 342-channel syndrome U-Net) + GPU-batched 16-metric neural syndrome polish (`polish_syndrome_neural`).
  - **Path A (Hybrid Exact):** Ultra-fast 16-metric exact syndrome verifier (`polish_syndrome_exact_16` + `v3/fast_label_metrics.py`).

### Key Debugging Lessons Learned
1. **Focal loss (`gamma=1.5`) breaks log-odds calibration:** It suppressed gradients above `p ≈ 0.9`, leaving `pair_acc = 0.9960` and causing `sure_thr=0.98` to create 627 superpixels on `32×32`. Switching to calibrated BCE (`focal_gamma=0.0`) immediately restored sharp probabilities and drove `32×32` to 100%.
2. **`ForwardNetV3` Huber `delta` & batch size:** `delta=0.05` + `bs=8192` stalled at `R² = 0.80`; changing to `delta=0.15` + `bs=2048` jumped `R²(all)` to `0.9939+` and `R²(16)` to `0.9994`.
3. **128×128 superpixel energy guard:** Unconstrained global Tabu degraded 500+ patch `128×128` graphs from 70% → 50%. Adding `decode_avg` warm-start + exact pixel-level Potts energy guard + monotonic ICM pushed `128×128` from **70.0% → 90.0%** with **100% exact patch shapes**.

### Full-Scale A100 Benchmark Table (`--preset full`, `b9ce0b3`)

| Size | Input | `v2` Baseline | `v3` + Old Decode | `v3` + Potts (Upgraded) | **`v3` + Neural (Path B)** | **`v3` + Exact16 (Path A)** | Shapes OK (Potts) | Win Exact |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **32×32** (n=100) | `exact_input` | 86.5% | 98.0% | 99.0% | **99.0%** | **100.0%** (100/100) | **100.0%** | **100.00%** |
| **32×32** (n=100) | `predicted_input` | 82.5% | 98.0% | 99.0% | **99.0%** | — | **100.0%** | **100.00%** |
| **64×64** (n=60) | `exact_input` | 53.3% | 90.0% | 96.7% | **96.7%** | **98.3%** (59/60) | **100.0%** | **99.999%** |
| **64×64** (n=60) | `predicted_input` | 58.3% | 90.0% | 96.7% | **96.7%** | — | **100.0%** | **99.997%** |
| **128×128** (n=30) | `exact_input` | 25.0% | 70.0% | **80.0%** | **86.7%** | **90.0%** (27/30) | **100.0%** (30/30) | **99.986%** |
| **128×128** (n=30) | `predicted_input` | 25.0% | 70.0% | **83.3%** | **90.0%** (27/30) | — | **100.0%** (30/30) | **99.986%** |

Saved local checkpoints: `inverse_experiments/checkpoints_v3_full/` (`forward_v3_best.pt`, `inverse_v3_best.pt`, `refiner_v3_best.pt`, `normalizer_v3.npz`).

---

## 4. Phase 3 — Identifiability, 1-Metric Ranking & MaskGIT (Issue #6)

### A. Phase-Transition & Single-Metric (`k=1`) Ranking (`v3/identifiability_sweep.py`, `out/phase3_identifiability.json`)
Evaluated on 8,000 unique $S_5 \times D_4$ `5×5` windows across all 5 NLM families:

| Subset / Single Metric | # Metrics | Unique Preimage % | Ambiguity (bits) |
|---|---:|---:|---:|
| `all_56` | 56 | 99.18% | 0.009 |
| `top_20` | 20 | 95.95% | 0.048 |
| `eco_10` | 10 | 94.85% | 0.064 |
| `eco_5` (`contag, ed, pd, shdi, ai`) | 5 | 94.83% | 0.065 |
| `eco_3` (`contag, ed, shdi`) | 3 | 92.84% | 0.094 |
| **`contag` alone (#1)** | **1** | **78.40%** | **0.254** |
| **`cohesion` alone (#2)** | **1** | **61.95%** | **0.568** |
| **`circle_cv` alone (#4)** | **1** | **53.90%** | **0.842** |
| **`para_cv` alone (#3)** | **1** | **50.19%** | **0.829** |
| `pr` alone (#52) | 1 | 0.00% | 11.154 |

Effective PCA dimensionality (95% variance) drops from **11** (`5×5` / `9×9`) to **7** on global `32×32` metrics.

### B. Conditional `MaskGITNetV3` (`k=1..56`, 5 NLM Families) (`v3/maskgit_v3.py`, `out/maskgit_eval_v3.json`)
Single 10.5M-param discrete masked generator trained on 4,800 mixed 5-family NLM maps (40 epochs, 11m54s on Colab L4):
- **1-metric global scalar → diverse landscapes:** `cohesion` MAE **2.80**, `ed` **0.156**, `shdi` **0.203**, `ai` **7.06**, `contag` **8.68** (structural diversity `0.235–0.318`).
- **5-metric global (`eco_5`):** `pd` MAE **0.015**, `ed` **0.188**, `shdi` **0.243**, `ai` **7.75**, `contag` **10.34** (diversity `0.254`).
- **64×64 Spatial Gradient (left fragmented → right connected):** Target `left=(contag 25, ed 1.0, ai 45) → right=(contag 45, ed 0.25, ai 88)` achieved **`left=(contag 27.0, ed 0.52, ai 75.2) → right=(contag 40.2, ed 0.29, ai 87.0)`** (diversity `0.321`).

---

## 5. Phase 3B — 5×5 Equifinality & Blind-Spot Atlas (Issue #8)

Script: `v3/equifinality_atlas.py` | Output: `out/phase3b_equifinality_atlas.json`
Figures: `out/fig_equifinality_gallery.png`, `out/fig_blindspot_heatmap.png`

Across 10,000 unique $S_5 \times D_4$ `5×5` windows (5 NLM families):
- **Least blind single metrics** (lowest mean unexplained variance across the other 15 metrics): **`ai` (`0.243`)**, **`cohesion` (`0.270`)**, **`para_cv` (`0.310`)**, **`iji` (`0.318`)**, **`contag` (`0.381`)**.
- **Most blind single metrics:** **`pr` (`0.652`)**, **`lpi` (`0.527`)**, **`np` (`0.516`)**, **`pd` (`0.494`)**.
- **Key structural blind spots discovered:**
  - `{ed, lsi, pladj}` are mutually redundant (`0.00–0.04` unexplained variance) yet **97% blind to `iji`**, **83% blind to `circle_cv`**, and **71% blind to `contag`**.
  - `{shdi, sidi}` are **77–79% blind to `ai`** and **81–84% blind to `iji`** (purely compositional).
- **Exact equivalence class spread (holding 1 metric fixed):**
  - `pr = 3.0`: **3,074** valid `5×5` patterns (`contag` spans `1.0 → 72.7`, `ai` `26.7 → 100.0`).
  - `np = 4.0`: **1,983** valid patterns (`contag` `0.2 → 68.7`, `ai` `38.2 → 100.0`).
  - `lpi = 48.0%`: **811** valid patterns (`contag` `0.2 → 42.6`, `ai` `28.4 → 100.0`).
  - `shdi = 1.05`: **286** valid patterns (`contag` `4.0 → 46.1`, `ai` `31.7 → 100.0`).
  - `contag = 19.83`: only **14** valid patterns (`ai` tightly bounded `69.6 → 84.2`).

### Phase 3C — Verified-Valid `32×32` Ensembles via CFG MaskGIT + Exact Polish (Issue #9)
Scripts: `v3/valid_ensemble_v3.py`, `v3/run_colab_valid_ensembles.py` | Output: `out/valid_ensembles_v3.json`, `out/fig_valid_ensembles_32x32.png`

Trained `MaskGITNetV3` with 10% unconditional dropout (Classifier-Free Guidance `cfg_scale = 2.0`, 50 epochs on `7,000` 5-family NLM maps, loss `0.623`) + boundary-preserving exact-metric polish (`n = 24` proposals → `6` maximally diverse verified-valid `32×32` landscapes per single metric):

| Single Metric Target | Raw CFG MAE | **Verified Final MAE** | Structural Diversity | Unconstrained Spread Across Valid Landscapes |
|---|---:|---:|---:|---|
| `pr = 3.0` *(weakest)* | 1.79 | **0.000** (100% valid) | 0.305 | `contag 22.1–36.6`, `lpi 16.8–60.0%` |
| `lpi = 35.0%` *(weak)* | 16.39 | **0.387%** | 0.436 | `contag 23.3–37.9`, `np 54–92` |
| `shdi = 1.25` *(medium)* | 0.171 | **0.013** | 0.505 | `np 81–132`, `lpi 26.2–55.4%` |
| `ed = 0.60` *(medium)* | 0.049 | **0.0095** (95.8% valid) | 0.433 | `contag 23.2–45.8`, `shdi 0.95–1.48`, `lpi 16.0–67.2%` |
| `contag = 38.0` *(strongest)* | 13.78 | **0.535** | 0.277 | Tightly constrains `ai 84.9–91.5`, `np 12–19`, `ed 0.22–0.39` |
| `np = 25` *(extensive scale note)* | 107.9 | 48.2 *(61–81)* | 0.472 | Extensive count metric (`5×5` normalizer vs `32×32` global scale mismatch) |

> **Scale-invariance insight:** Intensive metrics (`pr`, `lpi`, `shdi`, `ed`, `contag`, `ai`) transfer cleanly between `5×5` moving-window normalization and `32×32` global targets, whereas extensive count metrics (`np`, `ta`, `te`) require area-normalized density equivalents (`pd`, `ed`) when using a single multi-scale normalizer.

---

## 6. Phase 4 — Ecology Bridge: R Parity & Cross-Generator Transfer (Issue #7)

### A. R `landscapemetrics 2.2.1` Parity Audit (`v3/r_parity_check.py`, `v3/r_parity_reference.R`, `v3/run_colab_r_parity.py`)
Tested on 6 deterministic landscapes (`1,312` moving windows) against `terra 1.9-60` + `landscapemetrics 2.2.1`:
- **39 / 56 metrics have exact numerical parity** (after hectare/density unit scaling for `1m × 1m` cells; 34 pass with `< 1e-5` diff and 0 NaN mismatches; `pd`/`prd` match up to `float16` × `10⁶` rounding; `ai`/`relmutinf`/`shei` match to `0.0` on valid windows, differing only in 1-class NaN-vs-0 convention).
- **Documented convention differences:**
  - Core-area metrics (`cai_*`, `core_*`, `dcore_*`, `ndca`, `dcad`): `lsm_metrics.py` uses `consider_boundary = TRUE` vs R default `FALSE`.
  - `pladj` (`ratio=0.80`) & `contag` (`ratio=1.017`): R includes outer window border edges in adjacency denominator.
  - `shape_*` & `frac_*`: exact discrete `_min_perim(a)` vs R's continuous `0.25 * p / sqrt(a)`.
  - `lsm_l_cohesion` failed inside `terra::focal` in `landscapemetrics 2.2.1`; `rpr` requires `classes_max`.

### B. Zero-Shot Cross-Generator & Variable-Class Transfer (`v3/eval_cross_generator.py`, `out/eval_xgen_32.json`, `out/eval_xgen_64.json`)
Evaluated our full-scale `randomcluster_k5`-trained models zero-shot on unseen NLM families and `k = 3`:

| Landscape Family | 32×32 (`Exact16` / Neural) | 64×64 (`Exact16` / Neural) | `ForwardNetV3` R² | Win Exact |
|---|---:|---:|---:|---:|
| **`randomcluster_k5`** *(in-dist)* | **100.0% / 99.0%** | **98.3% / 96.7%** | 0.996+ | 100.0% |
| **`mosaic_k5`** *(unseen Voronoi)* | **100.0% / 100.0%** | **100.0% / 100.0%** | 0.992 / 0.990 | **100.0%** |
| **`gaussianfield_k3`** *(unseen fam + `k=3`)* | **97.5% / 97.5%** | **100.0% / 100.0%** | 0.993 / 0.980 | **99.96–100%** |
| **`gaussianfield_k5`** *(unseen GRF)* | **87.5% / 85.0%** | **84.0% / 84.0%** | 0.994 / 0.989 | **99.1–99.6%** |
| **`fbm_k5`** *(unseen fractal)* | **50.0% / 47.5%** | **40.0% / 40.0%** | 0.993 / 0.992 | 92.9–95.1% |
| **`percolation_k5`** *(fine pixel noise)* | 0.0% / 0.0% | 4.0% / 4.0% | 0.987 / 0.988 | 47.6–53.8% |

### C. Zero-Shot Real Satellite Land-Cover Reconstruction (`v3/eval_real_landcover.py`, `out/eval_real_landcover.json`)
Evaluated our saved full-scale `v3` weights (trained **strictly** on synthetic `nlm_randomcluster`, zero real training pixels!) directly on real European (**ESA CCI-LC Podlasie, Poland**) and US (**USGS NLCD Augusta, Georgia**) satellite land-cover rasters remapped to `≤ 5` classes (CORINE Level-1 style):

| Real Satellite Dataset | Size | `ForwardNetV3` R² | `v3` Old | `v3` Potts | **`v3` Neural (E)** | **`v3` Exact16 (E)** | **`v3` Neural (P)** | Exact `5×5` Windows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ESA CCI-LC Podlasie (Europe)** | `32×32` (n=30) | **0.9956** | 16.7% | 30.0% | **43.3%** | **43.3%** | **43.3%** | **97.20%** |
| **ESA CCI-LC Podlasie (Europe)** | `64×64` (n=15) | **0.9948** | 0.0% | 6.7% | 13.3% | 13.3% | **26.7%** | **97.58%** |
| **USGS NLCD Augusta (USA)** | `32×32` (n=30) | **0.9937** | 30.0% | 50.0% | **56.7%** | **60.0%** | **56.7%** | **94.35%** |
| **USGS NLCD Augusta (USA)** | `64×64` (n=15) | **0.9934** | 6.7% | 20.0% | 20.0% | 20.0% | **33.3%** | **98.49%** |

- `ForwardNetV3` achieves **`R² = 0.993–0.996`** zero-shot on real satellite imagery across both continents.
- Our Phase 2A/2B decoder + syndrome refiner **2×–3× boosted** exact recovery on real satellite tiles (`16.7% → 43.3%` Europe, `30.0% → 60.0%` USA, `94–98.5%` exact `5×5` windows) without a single real training example. Figure: `out/fig_real_satellite_reconstruction.png`.

### D. Universal Multi-Generator + Variable-`k` Training Ablation (`v3/run_colab_universal.py`, `out/eval_univ_xgen_32.json`, `out/eval_univ_real_landcover.json`)
Trained a smaller universal model (`base_c=96`, 10.6M params, 40 epochs) from scratch on `9,500` landscapes spanning all 5 NLM families × variable `k ∈ {2,3,4,5}`:
- **On `percolation_k5` (fine pixel noise):** Window exactness jumped **53.8% → 71.0%** (+17.2 pts), exact layout **0.0% → 6.7%**, and `ForwardNetV3` R² **0.9869 → 0.9955**.
- **On structured NLMs & variable `k`:** `mosaic_k5` **100.0%**, `randomcluster_k5` **93.3%** (`100%` shapes OK), `gaussianfield_k3` **93.3%**, `randomcluster_k3` **86.7%**, `gaussianfield_k5` **80.0%**, `fbm_k5` **36.7%**.
- **Key scaling takeaway vs. full `base_c=128` (`randomcluster_k5`):** On real satellite land cover (`podlasie_ccilc` **43.3% vs 13.3%**, `augusta_nlcd` **60.0% vs 36.7%**), the larger, longer-trained `base_c=128` (`21k` maps) model still outperformed the smaller mixed-from-scratch model (`base_c=96`, `9.5k` maps split across 20 `(family, k)` combinations) — showing that **full-scale pretraining + multi-generator fine-tuning** is strictly better than splitting a smaller budget from scratch.

---

## 7. Quick Reproduction Commands

```bash
# Local unit tests (no GPU needed)
cd inverse_experiments
python3 -m pytest v3/test_phase34_local.py -v

# Local Phase 3 identifiability sweep & Phase 3B equifinality/blind-spot atlas
python3 -m v3.identifiability_sweep --n-maps 100 --size 32 --max-unique-windows 8000 --out out/phase3_identifiability.json
python3 -m v3.equifinality_atlas --n-maps 120 --max-windows 10000
python3 -m v3.visualize_results

# Colab GPU / CPU one-command runners (via google-colab-cli)
colab run --gpu A100 --keep -s lmunet-full --timeout 0 inverse_experiments/v3/run_colab_job.py -- --preset full
colab run --gpu L4   --keep -s lmunet-mg   --timeout 0 inverse_experiments/v3/run_colab_maskgit.py
colab run                                   --timeout 0 inverse_experiments/v3/run_colab_r_parity.py
```

### Generated Figures (`inverse_experiments/out/`)
- `fig_v3_benchmarks_and_identifiability.png` — v2 vs. v3 full A100 recovery (`100% / 98% / 90%`), identifiability curve, and top 10 single metrics.
- `fig_maskgit_samples.png` — MaskGIT `k=1..56` generated landscapes, diverse `eco_5` samples, and `64×64` spatial gradients.
- `fig_equifinality_gallery.png` — Distinct valid `5×5` landscapes sharing the exact same single metric (`pr`, `np`, `lpi`, `ed`, `shdi`, `contag`).
- `fig_blindspot_heatmap.png` — 16×16 conditional unexplained-variance blind-spot matrix.
- `fig_valid_ensembles_32x32.png` — Phase 3C verified-valid `32×32` landscape ensembles hitting the exact same single metric (`pr`, `lpi`, `shdi`, `ed`, `contag`).
- `fig_real_satellite_reconstruction.png` — Phase 4 zero-shot reconstruction of real European (ESA CCI-LC Podlasie) & US (USGS NLCD Augusta) satellite land-cover patches.
