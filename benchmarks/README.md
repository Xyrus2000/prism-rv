# PRISM-RV Head-to-Head EPRV Benchmark Suite

This directory provides a self-contained, reproducible head-to-head comparison of **`PRISM-RV`** against the standard traditional and published EPRV stellar-activity mitigation algorithms actively used by HARPS, HARPS-N, ESPRESSO, EXPRES, and NEID teams.

## Algorithms Compared

### Traditional / Published EPRV Methods (`benchmarks/methods.py`)
1. **Geneva DACE DRS CCF** (`Mayor et al. 2003`) — Official 69-order observatory binary-mask CCF pipeline.
2. **`SERVAL` / `TERRA`** (`Zechmeister et al. 2018`, `prism_rv/baselines.py`) — 15-order `4σ`-clipped template matching.
3. **`LBL` (Line-by-Line)** (`Dumusque 2018`; `Artigau et al. 2022`) — Multi-order per-line RV extraction with `3σ` MAD outlier rejection and inverse-variance aggregation.
4. **`wobble`** (`Bedell et al. 2019`, *AJ* 158, 164) — Joint data-driven rest-frame stellar template + BERV-shifted Earth-frame telluric optical depth optimization in `ln λ`.
5. **`CCF + Linear Decorr`** — Classic HARPS/HARPS-N DRS workflow: multi-order binary-mask CCF (`FWHM`, `BIS`, `Contrast`) + Ridge linear decorrelation.
6. **`SCALPELS`** (`Collier Cameron et al. 2021`, *MNRAS* 505, 1699) — Shift-invariant CCF autocorrelation function (ACF) SVD projection.
7. **`FF'`** (`Aigrain et al. 2012`, *MNRAS* 419, 3147) — Linear decorrelation on `Ca II H&K` S-index and its smoothed time derivative `dS/dt`.
8. **`YARARA-lite`** (`Cretignier et al. 2020/2021`, *A&A* 653, A43) — Rest-frame Doppler-aligned residual spectrum `r₀` SVD/PCA decorrelation.
9. **`Multidim GP (CCF)`** (`Rajpaul et al. 2015`, *MNRAS* 452, 2269) — 3-output Quasi-Periodic GP on `(RV, FWHM, BIS)` predicting test activity strictly from `(FWHM, BIS)`.

### `PRISM-RV` Family
10. **`PRISM-RV v9-moe`** — 21-parameter optical-only zero-shot checkpoint.
11. **`PRISM-RV v9.5`** — 24-parameter zero-shot checkpoint with blue-order `Ca II H&K` SNR gate and pre-/post-2015 fiber LSF centering (`0%` planet absorption).
12. **`PRISM-RV v9.5 (+EB gain)`** — 24-parameter checkpoint + 1-DOF Empirical-Bayes per-star gain `γ_star` (`τ = 50`).
13. **`PRISM-RV + Multi-Output GP`** — Stage 2 Rajpaul+2015 2-output QP-GP on `[v₀(t), dv_act(t)]` using strictly planet-blind `K_va K_aa⁻¹ a` prediction.

## Running the Suite

```bash
python benchmarks/run_benchmarks.py --data-root F:\prism-rv-cache --out-dir benchmarks/results
```

Outputs:
- [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) — Full 13-algorithm comparison table with end-to-end CPU timings
- [results/benchmark_comparison.png](results/benchmark_comparison.png) — 3-panel visual comparison
- [results/benchmark_results.json](results/benchmark_results.json) — Machine-readable per-star and summary metrics

## Latest Verified Results (`F:\prism-rv-cache`, Single-Threaded CPU Timings)

![PRISM-RV vs Traditional EPRV Algorithms](results/benchmark_comparison.png)

| Algorithm | Mode | Solar Cycle 25 Val / Test (m/s) | 12 Quiet HARPS Median (Wins) | 6 Unseen Hosts Mean Resid (Wins) | Sun Time | Mean HARPS Time/Star |
|---|---|---:|---:|---:|---:|---:|
| `Geneva_DACE_CCF` | Observatory DRS (69 ord) | `2.402 / 2.548` | — | — | — | — |
| `SERVAL` | Unsupervised (15 ord) | `2.492 / 2.567` | `2.158` (`0/12`) | `3.569` (`0/6`) | `27.4s` | `1.00s` |
| `LBL` | Unsupervised (15 ord) | `2.451 / 2.544` | `2.151` (`6/12`) | `3.367` (`6/6`) | `16.8s` | `0.80s` |
| `wobble` | Per-Star Fit (15 ord) | `2.500 / 2.568` | `2.512` (`3/12`) | `3.583` (`4/6`) | `31.4s` | `7.63s` |
| `CCF_Linear_Decorr` | Per-Star Fit (15 ord) | `2.246 / 1.992` | `2.552` (`7/12`) | `3.009` (`4/6`) | `40.0s` | `1.58s` |
| `SCALPELS` | Per-Star Fit (15 ord) | `2.193 / 1.980` | `2.330` (`6/12`) | `3.478` (`4/6`) | `40.1s` | `1.58s` |
| `FF_Prime` | Per-Star Fit (CaHK+`dS/dt`) | `1.486 / 2.328` | `2.310` (`6/12`) | `4.054` (`4/6`) | `27.4s` | `1.00s` |
| `YARARA_Lite` | Per-Star Fit (`r₀` PCA) | `2.205 / 2.380` | `2.222` (`4/12`) | `3.411` (`4/6`) | `33.2s` | `1.22s` |
| `Multidim_GP_CCF` | Per-Star GP (FWHM/BIS) | `2.170 / 2.418` | `2.528` (`5/12`) | `2.814` (`4/6`) | `55.5s` | `7.55s` |
| **`PRISM_RV_v9_moe`** | **Zero-Shot (21p optical)** | **`2.111 / 2.231`** | **`1.888` (`9/12`)** | **`3.064` (`6/6`)** | **`18.2s`** | **`0.56s`** |
| **`PRISM_RV_v95`** | **Zero-Shot (24p +CaHK BG)** | **`1.862 / 2.047`** | **`1.860` (`9/12`)** | **`3.051` (`6/6`)** | **`19.1s`** | **`0.56s`** |
| **`PRISM_RV_v95_EB`** | **1-DOF EB Gain (24p)** | **`1.628 / 1.871`** | **`1.864` (`9/12`)** | **`3.014` (`6/6`)** | **`19.1s`** | **`0.95s`** |
| **`PRISM_RV_MOGP`** | **Stage 2 MOGP (train→test)** | **`1.807 / 1.915`** | **`2.151` (`7/12`)** | **`2.702` (`5/6`)** | **`24.0s`** | **`1.91s`** |

---

## Additional Specialized Benchmark Suites

1. **Gaia-DR4-Stratified HARPS Benchmark (`benchmarks/run_gaia_dr4_benchmark.py`):**
   - Evaluates pretrained `PRISM-RV v9.5` / `v9-moe` on 9 fresh HARPS targets vetted via Gaia DR4 (`non_single_star = 0`, `RUWE <= 1.4`) across `known_hosts`, `quiets`, and `unknowns`.
   - Report: [results_gaia_dr4/BENCHMARK_REPORT.md](results_gaia_dr4/BENCHMARK_REPORT.md)
2. **Multi-Resolution Optical Evaluation (`benchmarks/run_multi_resolution_eval.py`):**
   - Validates LSF-adaptive depth-bin scaling across `HARPS` ($R=115\text{k}$), `SOPHIE_HR` ($R=75\text{k}$), `ELODIE` ($R=42\text{k}$), and `SOPHIE_HE` ($R=40\text{k}$).
   - Results: [results_multires/multires_results.json](results_multires/multires_results.json)
3. **CARMENES DR1 `PRISM-RV-VISNIR` M-Dwarf Benchmark (`benchmarks/run_carmenes_benchmark.py`):**
   - Downloads Gaia-DR4-vetted CARMENES DR1 M dwarfs from GAVO TAP, trains the 27-parameter `PRISM-RV-VISNIR` (`+Hα & Ca II IRT`) checkpoint on 10 quiet M dwarfs, and benchmarks strictly out-of-sample against `SERVAL`, `LBL`, `CCF_Linear_Decorr`, `SCALPELS`, and `YARARA_Lite`.
   - Report: [results_carmenes/BENCHMARK_REPORT.md](results_carmenes/BENCHMARK_REPORT.md)
