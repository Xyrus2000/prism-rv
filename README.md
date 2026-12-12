# PRISM-RV

**Physics-guided Radial-velocity Invariant Spectral Model**

`PRISM-RV` is a lightweight (**24-parameter**), zero-shot, Doppler-gauge-invariant and systemic-velocity-invariant (`v_sys`-invariant) radial velocity (RV) activity-mitigation model for extreme-precision optical echelle spectrographs (`HARPS`, `HARPS-N`, `ESPRESSO`).

> **Note:** This is an independent open-source research codebase for zero-shot EPRV activity mitigation and exploratory candidate vetting—flagged signals are intended for Stage 2 Gaussian Process and multi-archive follow-up rather than standalone planetary confirmation.

Starting from an exact `float64` Fourier-phase Gauss–Newton Doppler residual `r₀ = shift(F_deblazed, -v₀) - s₀` around a star's frozen median template `s₀`, `PRISM-RV` extracts **six closed-form all-order photospheric line-shape moments** plus the **fractional chromospheric Ca II H&K S-index** (`(S - S_med) / S_med`) and routes them through a **Bounded RBF-Softmax Mixture of 3 Spectral-Type Linear Experts (`[F, G/Sun, K]`)** modulated by a **monotonic `sigmoid(log SNR)` Wiener gate**.

![PRISM-RV Multi-Benchmark Comparison](docs/figures/prism_rv_benchmarks.png)

---

## Key Benchmarks (Zero-Shot, Single Pretrained Checkpoint)

All models are evaluated on identical chronological splits (`≥ 30 d` quarantine gaps) against **9 traditional published EPRV algorithms** (`benchmarks/run_benchmarks.py`, CPU wall-clock timings):

| Model | Mode | Solar Cycle 25 Val / Test RMS | 12 Held-Out Quiet HARPS Standards | 6 Unseen Real HARPS Planet Hosts | Mean HARPS Time / Star |
|---|---|---:|---:|---:|---:|
| **Geneva DACE CCF** (69 ord) | Observatory DRS | `2.402 / 2.548 m/s` | — | — | — |
| **`SERVAL`** (15 clean ord) | Unsupervised | `2.492 / 2.567 m/s` | `2.158 m/s` (`0/12`) | `3.569 m/s` (Baseline) | `1.00 s` |
| **`LBL`** (Artigau+2022) | Unsupervised | `2.451 / 2.544 m/s` | `2.151 m/s` (`6/12`) | `3.367 m/s` (`6/6`) | `0.80 s` |
| **`SCALPELS`** (Collier Cameron+2021) | Per-Star Fit | `2.193 / 1.980 m/s` | `2.330 m/s` (`6/12`) | `3.478 m/s` (`4/6`) | `1.58 s` |
| **`CCF + Linear Decorr`** | Per-Star Fit | `2.246 / 1.992 m/s` | `2.552 m/s` (`7/12`) | `3.009 m/s` (`4/6`) | `1.58 s` |
| **`YARARA-lite`** (Cretignier+2020) | Per-Star Fit | `2.205 / 2.380 m/s` | `2.222 m/s` (`4/12`) | `3.411 m/s` (`4/6`) | `1.22 s` |
| **`wobble`** (Bedell+2019) | Per-Star Fit | `2.500 / 2.568 m/s` | `2.512 m/s` (`3/12`) | `3.583 m/s` (`4/6`) | `7.63 s` |
| **`Multidim GP`** (Rajpaul+2015, CCF) | Per-Star GP | `2.170 / 2.418 m/s` | `2.528 m/s` (`5/12`) | `2.814 m/s` (`4/6`) | `7.55 s` |
| **`PRISM-RV v9-moe`** (`21` params) | **Zero-Shot (optical)** | `2.111 / 2.231 m/s` (`-13.1%`) | `1.888 m/s` (`9/12`) | `3.064 m/s` (`6/6` wins) | **`0.56 s`** |
| **`PRISM-RV v9.5`** (`24` params) | **Zero-Shot (+`Ca II H&K` blue gate)** | **`1.862 / 2.047 m/s`** (**`-25.3% / -20.3%`**) | **`1.860 m/s`** (**`9/12`**) | **`3.051 m/s`** (**`6/6` wins**) | **`0.56 s`** |
| **`PRISM-RV v9.5 + EB`** (`+1` DOF) | **1-DOF Per-Star Gain** | **`1.628 / 1.871 m/s`** (**`-34.7% / -27.1%`**) | **`1.864 m/s`** (**`9/12`**) | **`3.014 m/s`** (**`6/6` wins**) | **`0.95 s`** |
| **`PRISM-RV + MOGP`** (Stage 2) | **2-Output QP-GP (blind)** | `1.807 / 1.915 m/s` (`1.447` dense Max) | `2.151 m/s` (`7/12`) | **`2.702 m/s`** (`5/6`) | `1.91 s` |

*See [benchmarks/results/BENCHMARK_REPORT.md](benchmarks/results/BENCHMARK_REPORT.md) and [benchmarks/results/benchmark_comparison.png](benchmarks/results/benchmark_comparison.png) for the full 13-algorithm comparison (including `FF'`). Zero-shot `PRISM-RV v9.5` runs single-threaded on CPU in **`0.56 s/star`** (`~1.8×` faster than `SERVAL`, `~2.8×` faster than `SCALPELS`/`CCF`, and `~13.5×` faster than `wobble` and `Multidim GP`), making large multi-thousand-star archive sweeps practical even without GPU acceleration.*

---

## Quickstart

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Run Unit Tests
```bash
pytest
```

### 3. Zero-Shot Inference with Pretrained Checkpoints (Selectable `numpy` or `torch` Core)
Pretrained weights are bundled in `checkpoints/` in both portable **`.json`** (zero PyTorch required) and **`.pt`** formats:
- `checkpoints/prism_rv_v95_cahk.{json,pt}` — **24-parameter `PRISM-RV v9.5 (+Ca II H&K)`** (default optical FGK model: `HARPS`, `HARPS-N`, `ESPRESSO`, `CORALIE`, `SOPHIE`, `ELODIE`, `EXPRES`, `NEID`)
- `checkpoints/prism_rv_v9_moe.{json,pt}` — **21-parameter `PRISM-RV v9-moe`** (automatic optical-only fallback when `Ca II H&K` coverage is absent)
- `checkpoints/prism_rv_visnir_v1.{json,pt}` — **27-parameter `PRISM-RV-VISNIR (+Hα & Ca II IRT)`** (red-optical / NIR cool-star M-dwarf model for `CARMENES VIS/NIR`)

```python
from prism_rv import HARPS, LogLambdaGridSpec, load_prism_rv_checkpoint

grid = LogLambdaGridSpec.from_instrument(HARPS, wave_min_angstrom=4200.0, wave_max_angstrom=6200.0, num_pixels=8192)

# Selectable core: backend="numpy" (default, zero PyTorch, ~2.4x faster startup, ~3.1x faster L-BFGS-B training)
# or backend="torch" (CUDA GPU support & autograd). Can also be set via PRISM_RV_BACKEND=numpy|torch.
engine = load_prism_rv_checkpoint("checkpoints/prism_rv_v95_cahk.json", backend="numpy")

# flux, sig, dq: [N_epochs, 15, 8192], ec: [N_epochs, 4] (berv, lsf, airmass, snr), cahk: [N_epochs] or None
# rv_m_s = engine.predict_star(grid, flux, sig, dq, ec, tpl, cahk_s_index=cahk, bjd=bjd)
```

See **[docs/BACKENDS.md](docs/BACKENDS.md)** for a full pros/cons comparison and CPU/training benchmarks of the `numpy` vs `torch` cores.

### 4. Blind Exoplanet Hunt & Stage 2 GP Candidate Vetting
*(Note: `data/` is gitignored and starts empty; `hunt_exoplanets.py` automatically downloads and stages public ESO Phase 3 / CARMENES DR1 spectra into `data/` on first run, while `scripts/stage_harpsn_solar.py` and `scripts/download_eso_harps_cohort.py` stage the Solar and HARPS cohort datasets for `run_benchmarks.py`.)*

```bash
# Discover unconfirmed bright FGK stars (ESO Phase 3 TAP + NASA + SIMBAD + Gaia DR4 RUWE/NSS vetting)
python scripts/hunt_exoplanets.py --discover-targets --num-targets 25 --targets-json targets.json

# Run zero-shot PRISM-RV v9.5 (+Ca II H&K, with automatic v9-moe fallback) + SERVAL cross-check
python scripts/hunt_exoplanets.py --targets-json targets.json --out-dir runs/blind_hunt

# Discover and hunt unconfirmed CARMENES DR1 M dwarfs using PRISM-RV-VISNIR (+Hα & Ca II IRT)
python scripts/hunt_exoplanets.py --instrument CARMENES --discover-targets --num-targets 20 --targets-json targets_carmenes.json
python scripts/hunt_exoplanets.py --instrument CARMENES --targets-json targets_carmenes.json --data-dir data/carmenes_dr1 --cache-dir data/carmenes_fits_cache --out-dir runs/carmenes_hunt

# Stage 2 temporal Quasi-Periodic Rotation GP vetting for any individual candidate
python scripts/vet_candidate_gp.py --star-dir data/eso_harps_blind_hunt/<STAR_ID> --stellar-mass 1.0

# Reproduce the full 13-algorithm EPRV benchmark suite (PRISM-RV vs. traditional methods)
python benchmarks/run_benchmarks.py --data-root data --out-dir benchmarks/results
```

---

## Repository Layout

```text
prism-rv/
├── benchmarks/
│   ├── methods.py                    # Multi-order CCF, SCALPELS, LBL, wobble, FF', YARARA-lite, Multidim GP
│   ├── run_benchmarks.py             # Reproducible 13-algorithm, 3-benchmark + timing runner
│   ├── run_gaia_dr4_benchmark.py     # Gaia-DR4-stratified HARPS benchmark (known hosts, quiets, unknowns)
│   ├── run_multi_resolution_eval.py  # Multi-resolution validation (HARPS 115k, SOPHIE 75k/40k, ELODIE 42k)
│   ├── run_carmenes_benchmark.py     # CARMENES DR1 downloader, PRISM-RV-VISNIR trainer & M-dwarf benchmark
│   └── results/                      # BENCHMARK_REPORT.md, benchmark_comparison.png, benchmark_results.json
├── checkpoints/
│   ├── prism_rv_v95_cahk.pt          # Pretrained 24-param PRISM-RV v9.5 (+Ca II H&K, optical FGK)
│   ├── prism_rv_v9_moe.pt            # Pretrained 21-param PRISM-RV v9-moe (optical fallback)
│   └── prism_rv_visnir_v1.pt         # Pretrained 27-param PRISM-RV-VISNIR (+Hα & Ca II IRT, CARMENES M dwarfs)
├── docs/
│   ├── PRISM_RV_TECHNICAL_PAPER.md   # Full mathematical formulation & multi-benchmark report
│   ├── main.tex                      # LaTeX manuscript source
│   ├── main.pdf                      # Compiled 8-page paper PDF
│   ├── references.bib                # BibTeX references
│   └── figures/
│       ├── prism_rv_benchmarks.png   # 4-panel benchmark & expert-weight figure
│       └── hd125881_vetting.png      # HD 125881 GLS, window function & phase-folded RV figure
├── prism_rv/
│   ├── model.py                      # PhysicsInvariantRVModel (LSF-adaptive bins), BoundedMoELinearRV, EB gain
│   ├── visnir_model.py               # PRISMRVVisNIRModel (27-param cool-star MoE with Hα & Ca II IRT)
│   ├── fusion.py                     # Multi-spectrograph fusion (HARPS, ESPRESSO, HARPS-N, CORALIE, SOPHIE) & offset GLS
│   ├── contracts.py                  # InstrumentSpec (HARPS/N, ESPRESSO, CORALIE, EXPRES, NEID, SOPHIE, ELODIE, CARMENES)
│   ├── forward_model.py              # Exact float64 Fourier Doppler shift
│   ├── baselines.py                  # SERVAL-style template-matching baseline
│   ├── metrics.py                    # Generalized Lomb–Scargle (GLS), Baluev & bootstrap FAP, window function
│   ├── astro_methods.py              # CCF FWHM & BIS activity indicators
│   ├── orbits.py                     # Circular/Keplerian orbit fitting & M sin i estimation
│   ├── preprocess.py                 # Order filtering, two-pass template, outlier masking, fiber alignment
│   ├── vetting.py                    # Stage 2 QP-GP, Multi-Output GP (Rajpaul+2015), coherence & chromaticity
│   └── data/
│       ├── eso_harps.py              # Zero-auth ESO Phase 3 TAP client + Ca II H&K / blue-SNR / Hα extraction
│       ├── gaia_dr4.py               # Gaia DR4 ESA Archive TAP client (RUWE, non_single_star, SB2 vetting)
│       ├── ohp_spectrographs.py      # SOPHIE (HR/HE) & ELODIE FITS stager + exact LSF resolution convolution
│       ├── carmenes.py               # GAVO TAP CARMENES DR1 VIS/NIR downloader, Hα & Ca II IRT stager
│       ├── streaming.py              # Zero-copy float32/float64 memmap store
│       └── splits.py                 # Chronological time-disjoint train/val/test splitter
├── scripts/
│   ├── train_prism_rv.py             # Reproducible joint training & 3-benchmark evaluation
│   ├── hunt_exoplanets.py            # Zero-shot blind exoplanet hunt (HARPS / ESPRESSO / CARMENES + Gaia DR4)
│   ├── vet_candidate_gp.py           # Stage 2 temporal QP-GP + multi-diagnostic candidate vetting
│   ├── stage_harpsn_solar.py         # Public DACE 10-year HARPS-N Solar Cycle stager
│   └── plot_benchmarks.py            # Regenerates docs/figures/prism_rv_benchmarks.png
└── tests/
    └── test_prism_rv.py              # Doppler-gauge, blue-SNR gate, fiber centering, fusion & MOGP tests
```

---

## Documentation
- **[PRISM-RV Technical Paper](docs/PRISM_RV_TECHNICAL_PAPER.md)** — Mathematical formulation, physical interpretability of learned expert weights, and full EPRV benchmarks.
- **[LaTeX Manuscript](docs/main.tex)** ([PDF](docs/main.pdf)) — Standalone 8-page paper source and compiled PDF.
- **[Benchmark Report](benchmarks/results/BENCHMARK_REPORT.md)** — Full 13-algorithm EPRV comparison, 8-star VLT ESPRESSO transfer, and runtime benchmarks.
- **[Gaia DR4 Stratified HARPS Benchmark](benchmarks/results_gaia_dr4/BENCHMARK_REPORT.md)** — Zero-shot evaluation on fresh Gaia-DR4-vetted known hosts, quiets, and unknowns.
- **[CARMENES DR1 VISNIR Benchmark](benchmarks/results_carmenes/BENCHMARK_REPORT.md)** — 27-parameter `PRISM-RV-VISNIR` head-to-head M-dwarf evaluation on CARMENES DR1.
- **Zenodo Archive:** [https://doi.org/10.5281/zenodo.24872558](https://doi.org/10.5281/zenodo.24872558)

## License
MIT License — see [LICENSE](LICENSE).
