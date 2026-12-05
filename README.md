# PRISM-RV

**Physics-guided Radial-velocity Invariant Spectral Model**

`PRISM-RV` is a lightweight (**24-parameter**), zero-shot, Doppler-gauge-invariant and systemic-velocity-invariant (`v_sys`-invariant) radial velocity (RV) activity-mitigation model for extreme-precision optical echelle spectrographs (`HARPS`, `HARPS-N`, `ESPRESSO`).

Starting from an exact `float64` Fourier-phase Gauss–Newton Doppler residual `r₀ = shift(F_deblazed, -v₀) - s₀` around a star's frozen median template `s₀`, `PRISM-RV` extracts **six closed-form all-order photospheric line-shape moments** plus the **fractional chromospheric Ca II H&K S-index** (`(S - S_med) / S_med`) and routes them through a **Bounded RBF-Softmax Mixture of 3 Spectral-Type Linear Experts (`[F, G/Sun, K]`)** modulated by a **monotonic `sigmoid(log SNR)` Wiener gate**.

![PRISM-RV Multi-Benchmark Comparison](docs/figures/prism_rv_benchmarks.png)

---

## Key Benchmarks (Zero-Shot, Single Pretrained Checkpoint)

All models are evaluated zero-shot on identical chronological splits (`≥ 30 d` quarantine gaps) with zero per-star refitting and zero `v_sys` alignment:

| Model | Trainable Params | 10-Yr Solar Cycle 25 Val / Test RMS | 12 Held-Out Quiet HARPS Standards | Unseen Real HARPS Planet Hosts |
|---|---:|---:|---:|---|
| **`SERVAL`** (15 clean orders) | — | `2.492 / 2.567 m/s` | `2.072 m/s` | Baseline |
| **Geneva DACE CCF** (69 orders) | — | `2.402 / 2.548 m/s` | — | Official observatory DRS |
| **`PRISM-RV v9-moe`** (optical only) | `21` | `2.110 / 2.231 m/s` (`-13.1%`) | `2.019 m/s` (`8/12` wins) | `5/6` wins (`8.6×`–`3,013×` sharper FAP) |
| **`PRISM-RV v9.5` (+`Ca II H&K`)** | **`24`** | **`1.859 / 2.061 m/s`** (**`-25.4% / -19.7%`**) | **`2.006 m/s`** (`8/12` wins) | `HD 69830` **`107×`** sharper FAP; `HD 38858` **`-29.5%`** |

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

### 3. Zero-Shot Inference with Pretrained Checkpoints
Pretrained weights are bundled in `checkpoints/`:
- `checkpoints/prism_rv_v95_cahk.pt` — **24-parameter `PRISM-RV v9.5 (+Ca II H&K)`** (default)
- `checkpoints/prism_rv_v9_moe.pt` — **21-parameter `PRISM-RV v9-moe`** (automatic optical-only fallback when `Ca II H&K` coverage is absent)

```python
import torch
from prism_rv import (
    HARPS,
    LogLambdaGridSpec,
    PRISMRVModel,
    PhysicsInvariantRVModel,
    V9_MOE_CLEAN_IDX,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
grid = LogLambdaGridSpec.from_instrument(HARPS, wave_min_angstrom=4200.0, wave_max_angstrom=6200.0, num_pixels=8192)

state = torch.load("checkpoints/prism_rv_v95_cahk.pt", map_location="cpu", weights_only=True)
model = PRISMRVModel(n_features=int(state["f_scale"].shape[-1]), n_experts=3).to(device).eval()
model.load_state_dict(state["moe"], strict=True)

# flux, sig, dq: [N_epochs, 15, 8192], ec: [N_epochs, 4] (berv, lsf, airmass, snr), cahk: [N_epochs] or None
# rv_m_s = model.predict_star(extractor, state["f_scale"], flux, sig, dq, ec, tpl, device, cahk_s_index=cahk)
```

### 4. Blind Exoplanet Hunt & Stage 2 GP Candidate Vetting
```bash
# Discover unconfirmed bright FGK stars from ESO Phase 3 TAP + NASA Exoplanet Archive + SIMBAD
python scripts/hunt_exoplanets.py --discover-targets --num-targets 25 --targets-json targets.json

# Run zero-shot PRISM-RV v9.5 (+Ca II H&K, with automatic v9-moe fallback) + SERVAL cross-check
python scripts/hunt_exoplanets.py --targets-json targets.json --out-dir runs/blind_hunt

# Stage 2 temporal Quasi-Periodic Rotation GP vetting for any individual candidate
python scripts/vet_candidate_gp.py --star-dir data/eso_harps_blind_hunt/HD_125881 --stellar-mass 1.0
```

---

## Repository Layout

```text
prism-rv/
├── checkpoints/
│   ├── prism_rv_v95_cahk.pt          # Pretrained 24-param PRISM-RV v9.5 (+Ca II H&K)
│   └── prism_rv_v9_moe.pt            # Pretrained 21-param PRISM-RV v9-moe (optical fallback)
├── docs/
│   ├── PRISM_RV_TECHNICAL_PAPER.md   # Full mathematical formulation & multi-benchmark report
│   └── figures/
│       └── prism_rv_benchmarks.png   # 4-panel benchmark & expert-weight figure
├── prism_rv/
│   ├── model.py                      # PhysicsInvariantRVModel, BoundedMoELinearRV (PRISMRVModel)
│   ├── contracts.py                  # InstrumentSpec (HARPS, HARPS-N, ESPRESSO), LogLambdaGridSpec
│   ├── forward_model.py              # Exact float64 Fourier Doppler shift
│   ├── baselines.py                  # SERVAL-style template-matching baseline
│   ├── metrics.py                    # Generalized Lomb–Scargle (GLS) periodogram & metrics
│   ├── astro_methods.py              # CCF FWHM & BIS activity indicators
│   ├── orbits.py                     # Circular/Keplerian orbit fitting & M sin i estimation
│   ├── preprocess.py                 # Order filtering, template computation, HARPS fiber alignment
│   ├── vetting.py                    # Stage 2 Quasi-Periodic Rotation GP, split-half & chromaticity
│   └── data/
│       ├── eso_harps.py              # Zero-auth ESO Phase 3 TAP client + Ca II H&K / Hα extraction
│       ├── streaming.py              # Zero-copy float32/float64 memmap store
│       └── splits.py                 # Chronological time-disjoint train/val/test splitter
├── scripts/
│   ├── train_prism_rv.py             # Reproducible joint training & 3-benchmark evaluation
│   ├── hunt_exoplanets.py            # Zero-shot blind exoplanet hunt (HARPS / ESPRESSO)
│   ├── vet_candidate_gp.py           # Stage 2 temporal QP-GP + multi-diagnostic candidate vetting
│   ├── stage_harpsn_solar.py         # Public DACE 10-year HARPS-N Solar Cycle stager
│   └── plot_benchmarks.py            # Regenerates docs/figures/prism_rv_benchmarks.png
└── tests/
    └── test_prism_rv.py              # Doppler-gauge, BERV, Ca II H&K, fallback & checkpoint tests
```

---

## Documentation
- **[PRISM-RV Technical Paper](docs/PRISM_RV_TECHNICAL_PAPER.md)** — Mathematical formulation, physical interpretability of learned expert weights, and full ablation benchmarks.

## License
MIT License — see [LICENSE](LICENSE).
