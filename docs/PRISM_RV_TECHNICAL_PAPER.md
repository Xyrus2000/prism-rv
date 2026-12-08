# PRISM-RV: A 24-Parameter Physics-Guided Bounded-Gate Mixture of Spectral-Type Linear Experts for Zero-Shot Extreme-Precision Radial Velocities

**Standalone Technical Report (`prism_rv/model.py`)**

---

## Abstract

We introduce **`PRISM-RV`** (*Physics-guided Radial-velocity Invariant Spectral Model*), a **24-parameter** (`21`-parameter optical-only), zero-shot radial velocity (RV) activity-mitigation model for high-resolution optical echelle spectrographs (`HARPS`, `HARPS-N`, `ESPRESSO`). Starting from an exact `float64` Gauss–Newton Doppler-gauge-invariant residual `r₀ = shift(F_deblazed, -v₀) - s₀` around a frozen stellar template `s₀`, `PRISM-RV` extracts **six closed-form, all-order physical line-shape moments**—blue-to-red chromatic RV slope, mean line depth, line width (`∂²s₀/∂v²`), Gram–Schmidt-orthogonalized bisector asymmetry (`∂³s₀/∂v³ ⊥ ∂s₀/∂v`), shallow-minus-deep convective-blueshift gradient (`v_shallow - v_deep`), and deep-core chromospheric fill-in—optionally augmented with the **instrument-independent fractional `Ca II H&K` S-index** (`(S - S_med) / S_med`), and predicts the activity-induced velocity shift via a **Bounded RBF-Softmax Mixture of 3 Spectral-Type Linear Experts (`[F, G/Sun, K]`)** modulated by a **monotonic `sigmoid(log SNR)` Wiener gate**.

Controlled benchmarks across 17 quiet HARPS standards (`846` epochs), a 10-year public DACE HARPS-N Solar Cycle dataset (`2015–2025`, `1,767` spectra), and 6 unseen multi-planet hosts demonstrate why this compact architecture consistently improves upon nine established EPRV baselines (`SERVAL`, 69-order Geneva DACE CCF, `LBL`, `wobble`, CCF indicator decorrelation, `SCALPELS`, `FF'`, `YARARA-lite`, and `Multidim GP`): (1) exact full-resolution velocity derivatives preserve `4–9`-pixel photospheric line-core distortions; (2) bounded spectral-type and SNR gates eliminate linear extrapolation blowup on extreme F/K stars; and (3) strict linearity in the physical observables preserves amplitude extrapolation from Solar Minimum (`2015–2021`) into Solar Cycle 25 Maximum (`2023–2025`). Trained once jointly on 18 stars (`~33 s`, zero per-star refitting, zero `v_sys` alignment, `< 0.05 m/s` Doppler-gauge closure), **`PRISM-RV v9.5 (+Ca II H&K)`** slashes held-out Solar Cycle 25 RMS to **`1.862 m/s` (val) / `2.047 m/s` (test, `-20.3%` vs. `SERVAL`, `-19.7%` vs. 69-order Geneva CCF; `1.628 / 1.871 m/s` with 1-DOF EB gain)**, lowers median RMS across 12 held-out quiet HARPS standards (`1.860` vs. `2.158 m/s`, `9/12` wins), achieves `6/6` wins on unseen multi-planet hosts (`3.051` vs. `3.569 m/s` mean residual RMS; `HD 69830` FAP `107×` sharper; `HD 38858` `-29.5%` residual RMS), and enables zero-shot blind archive sweeps across 79 unconfirmed HARPS/ESPRESSO stars.

---

## 1. Scientific Motivation

High-resolution (`R = 115,000–140,000`) optical EPRV spectroscopy measures sub-m/s Keplerian planetary tugs amidst `1–5 m/s` stellar magnetic activity jitter driven by two primary physical mechanisms:
1. **Convective blueshift suppression in magnetic faculae/plages** (~80% of solar-type RV jitter): shallow absorption lines (`0.03 ≤ 1 - s₀ < 0.35`, forming deep in the photosphere) experience strong convective blueshift suppression, while deep line cores (`1 - s₀ ≥ 0.60`, forming higher) experience chromospheric fill-in and much weaker convective shifts.
2. **Cool starspots and Zeeman/line-shape distortions:** wavelength-dependent spot contrast creates a blue-to-red chromatic RV slope (`v_blue - v_red`), symmetric line broadening (`∂²s₀/∂v²`), and antisymmetric bisector skew (`∂³s₀/∂v³`).

Evaluating physics-guided linear models on real ESO HARPS and HARPS-N Solar archives highlighted two structural design requirements:
- **Full-resolution photospheric derivatives:** Line-core convective-blueshift distortions span `4–9` pixels (`3–7 km/s`), requiring exact unbinned velocity derivatives around a frozen template rather than coarse spectral pooling.
- **Bounded spectral-type gating with linear observables:** Unbounded linear interactions `z_eff · x` blow up on cool K-dwarf / hot F-star edges (`HD 40307`, `HD 4307`), whereas bounded nonlinear gating in `(z_eff, SNR)` combined with strict linearity in the physical activity observables `x(t)` eliminates edge blowup while preserving exact amplitude extrapolation from Solar Minimum (`2015–2021`) into Solar Cycle 25 Maximum (`2023–2025`).

---

## 2. Architecture & Exact Mathematical Formulation

### 2.1 Exact `float64` Doppler-Gauge-Invariant Stem
For each target star, we compute a frozen reference template `s₀(o, l)` (`nanmedian` over valid data-quality pixels, `requires_grad=False`) on `15` clean optical orders (`4200–6012 Å`, `8192 px/order`) in uniform `ln λ`. These `15` orders are selected as the common intersection with `≥ 98%` valid pixel coverage across the training cohort, avoiding both low-SNR far-blue orders (`< 4200 Å`, handled separately via `Ca II H&K`) and red orders (`> 6012 Å`) heavily contaminated by telluric `O₂`/`H₂O` absorption. After polynomial deblazing, two iterations of `4σ`-clipped `float64` Fourier-phase Gauss–Newton alignment yield the baseline shift `v₀(t)` (`< 1 cm/s` closure). Shifting back by `-v₀(t)` yields the **exact Doppler-gauge-invariant residual**:

```text
r₀(o, l, t) = shift_float64(F_deblazed(o, l, t), -v₀(t)) - s₀(o, l)
```

Under any injected planetary Doppler shift `v_pl(t)`, `v₀ → v₀ + v_pl` while `r₀` is **mathematically unchanged** (`r₀ → r₀`), guaranteeing zero planetary signal absorption by construction. To prevent circularity in training and benchmark splits, `s₀` and all per-star feature medians are computed strictly from training epochs (excluding `> 5σ` MAD RV outliers); for zero-shot inference on unseen planet hosts, pre-template epoch screening (`select_clean_template_epochs`) masks low-DQ, flare, or low-SNR frames and optional two-pass Doppler-aligned template construction (`compute_two_pass_template`) eliminates line-broadening circularity even for large-amplitude (`K ≳ 10²–10³ m/s`) companions.

### 2.2 Seven Closed-Form Physical Observables (`v_sys`-Invariant)
From the star's own frozen template `s₀`, we compute exact velocity derivatives `d₁ = ∂s₀/∂v`, `d₂ = ∂²s₀/∂v²`, Gram–Schmidt-orthogonalized third derivative `d₃_orth = d₃ - (<d₃, d₁>/<d₁, d₁>) d₁` (strictly orthogonal to Doppler shift), and line-depth profile `d₀ = 1 - s₀`. Using `4σ`-clipped inverse-variance projections across all `~120,000` spectral pixels, we extract **6 ultra-high-SNR optical observables** plus **1 chromospheric observable**:

1. **`chrom_rv_slope`**: Blue-to-red linear gradient of per-order RV residuals `v_o - v₀` across the 15 orders (cool starspot contrast; identically `0` for achromatic planets).
2. **`depth_mean`**: All-order projection `<r₀, d₀> / <d₀, d₀>` (effective temperature / line contrast).
3. **`fwhm_mean`**: All-order projection `<r₀, d₂> / <d₂, d₂> × 10⁻⁶` (Zeeman / PSF line broadening).
4. **`bis_mean`**: All-order projection `<r₀, d₃_orth> / <d₃_orth, d₃_orth> × 10⁻⁹` (convective-blueshift bisector asymmetry).
5. **`v_shallow - v_deep`**: Weighted RV difference between shallow-line pixels (`0.03 ≤ 1 - s₀ < 0.35`) and deep-line pixels (`1 - s₀ ≥ 0.35`) — **Pearson `r = +0.763`** with 10-year official Geneva solar RV while strictly `0` for any planet.
6. **`core_fill_in`**: Contrast difference between deep line cores (`1 - s₀ ≥ 0.60`) and very shallow lines (`0.03 ≤ 1 - s₀ < 0.18`) — **Pearson `r = -0.809`** with 10-year official Geneva solar RV.
7. **`cahk_rel_S` (`v9.5`)**: Instrument-independent fractional Mount Wilson `Ca II H&K` S-index variation `(S - S_med) / S_med` (`3933.66 / 3968.47 Å` over `V/R` continuum bands, clipped to `[-1, +1]`) — **Pearson `r = +0.876`** with 10-year official Geneva solar RV. Modulated by a parameter-free monotonic **blue-order SNR Wiener gate** `g_blue(CaSN) = sigmoid(6 * ln(CaSN / 50))` so high-SNR solar-type spectra (`CaSN > 60`, `g_blue > 0.999` on the Sun) retain full chromospheric leverage while faint/cool stars with noisy far-blue orders (`CaSN ~ 25–45`, e.g., `HD 40307`, `HD 157172`) smoothly roll off toward the optical moments. When `Ca II H&K` coverage is absent, `PRISM-RV` automatically falls back to the 6-feature `v9-moe` checkpoint.

These observables map cleanly onto established EPRV diagnostics without binary mask assumptions: `fwhm_mean` and `bis_mean` are full-spectrum template-space analogues of CCF FWHM and BIS, `chrom_rv_slope` is the direct analogue of `SERVAL`'s chromatic index `crx`, `cahk_rel_S` tracks chromospheric emission analogously to `log R'_HK` without `B - V` bolometric conversions, and `v_shallow - v_deep` / `core_fill_in` capture depth-stratified convective blueshift suppression.

All features are **100% independent of systemic velocity `v_sys`** (no rest-frame shifting required) and explicitly exclude `BERV` (eliminating annual/harmonic leakage). Each star's optical features are median-centered (separately pre-/post-May 2015 on multi-decade HARPS stars with `≥ 8` epochs per side across `BJD = 2457170.0` so instrumental fiber-upgrade LSF discontinuities do not leak into `fwhm_mean` or `bis_mean`), standardized by the global training scale `f_scale`, and Winsorized to `[-5σ, +5σ]` to guard against corrupted archive exposures.

### 2.3 Bounded-Gate Mixture of 3 Spectral-Type Linear Experts (`24` Parameters)
An automatic spectral-type proxy is computed directly from the frozen template's mean absorption depth averaged over all valid pixels across the `15` clean orders, `z_eff = clip((mean(1 - s₀) - 0.12) / 0.05, -2.5, +2.5)` (`F` stars `< 0`, Solar `G2V ≈ 0`, `K` dwarfs `> 0`), and routed through three fixed smooth RBF centers `c = [-1.0, 0.0, +1.0]` (`σ_c = 0.75`) with `SNR` clipped to `[10, 600]`:

```text
p_k(z_eff)  = softmax_k( -0.5 * ((z_eff - c_k) / 0.75)^2 )     # bounded in [0, 1]
g(SNR)      = sigmoid( softplus(a) * (ln(SNR / 150) - b) )      # monotonic in (0, 1)
w_eff(star) = g(SNR) * sum_{k=1..3} p_k(z_eff) * w_k           # 3 x 7 = 21 weights
dv_act(t)   = w_eff(star) · clip(x(t) / f_scale, -5, +5) + b_0  # strictly linear in x(t)
v_hat(t)    = v₀(t) - dv_act(t)
```

Total trainable parameters: `21` expert weights + `2` SNR gate parameters + `1` scalar bias = **`24` parameters** (`21` parameters in the optical-only `v9-moe` fallback). Trained jointly via exact L-BFGS Huber–Ridge optimization (`50%` weight on 17 quiet HARPS standards `845` train epochs + `50%` weight on 2015–2021 HARPS-N Sun `1,149` train epochs) with hierarchical expert shrinkage `α ||w_mean||² + λ_diff ∑||w_k - w_mean||²` in `~33 s`.

### 2.4 Opt-In Empirical-Bayes Gain, Multi-Spectrograph Fusion & Stage 2 Multi-Output GP
- **1-DOF Empirical-Bayes Per-Star Gain (`eb_gain_tau`):** Because `PRISM-RV`'s predicted activity vector `a(t) = w_eff · x(t)` is strictly planet-blind, callers who want per-star inclination/metallicity amplitude calibration can opt in to `γ_star = clip((<a_c, v0_c> + τ·1.0) / (<a_c, a_c> + τ), 0, 1.5)` (`τ = 50 (m/s)²`), cutting Solar Cycle 25 RMS to **`1.628 / 1.871 m/s`** while keeping mean Keplerian injection bias to `~1%` (strict zero-shot `eb_gain_tau=None` remains the default with `0.00%` absorption).
- **Multi-Spectrograph Fusion (`prism_rv/fusion.py`):** `fuse_multi_spectrograph_star` stitches observations across `HARPS` (pre-/post-2015), `VLT ESPRESSO`, `HARPS-N`, and `CORALIE` (`C98`/`C07`/`C14`) by building an independent frozen template `s_{0,m}` per instrument segment and providing an exact offset-marginalized weighted GLS periodogram (`multi_instrument_gls`).
- **Stage 2 Multi-Output QP-GP (`prism_rv/vetting.py`):** `fit_multi_output_gp` couples `v₀(t)` with `PRISM-RV`'s planet-blind `dv_act(t)` in a Rajpaul et al. (2015) 2-output Quasi-Periodic GP (`V_c G(t) + V_r dG/dt(t)`), capturing the `90°`-phase-shifted rotational spot quadrature term on dense campaigns and individual candidate vetting.

---

## 3. Benchmarks, Results & Physical Interpretability

![PRISM-RV Multi-Benchmark Comparison](figures/prism_rv_benchmarks.png)

### 3.1 Chronological Splits & Leakage Controls
All models are evaluated on identical chronological splits constructed via `make_time_disjoint_splits` (`65%` train, `15%` validation, `~20%` test by epoch count) with strict `≥ 30.0 d` quarantine buffers at both train/validation and validation/test boundaries (exceeding the `~25–27 d` solar rotation period). For the 10-year HARPS-N Solar Cycle (`1,767` spectra, exact `v_true = 0`), this yields `1,149` training epochs (`2015–2021`), validation (`2021–2023`), and held-out Solar Cycle 25 Maximum test (`2023–2025`). The 17 quiet HARPS standards follow the same chronological split with `s₀`, per-star feature medians, and pre-/post-May 2015 fiber-upgrade offsets computed strictly on training epochs (reporting the 12 standards with sufficient held-out test epochs). The 6 real HARPS exoplanet hosts (`HD 10180`, `HD 69830`, `HD 40307`, `HD 157172`, `HD 114853`, `HD 38858`) are 100% unseen stars never used during training or model selection.

### 3.2 Head-to-Head Comparison vs. Published EPRV Algorithms

Evaluated on identical chronological splits (`≥ 30 d` quarantine gaps) using `benchmarks/run_benchmarks.py` (end-to-end single-threaded CPU wall-clock timings):

| Algorithm | Mode | Reference | Solar Cycle 25 Val / Test (m/s) | 12 Quiet HARPS Median (Wins) | 6 Unseen Hosts Mean Resid (Wins) | Sun Time (1,767 ep) | Mean HARPS Time/Star |
|---|---|---|---:|---:|---:|---:|---:|
| `Geneva_DACE_CCF`* | Observatory DRS (69 ord) | Mayor+2003 / DACE | `2.402 / 2.548` | — | — | — | — |
| `SERVAL` | Unsupervised (15 ord) | Zechmeister+2018 | `2.492 / 2.567` | `2.158` (`0/12`) | `3.569` (`0/6`) | `27.4s` | `1.00s` |
| `LBL` | Unsupervised (15 ord) | Dumusque 2018 / Artigau+2022 | `2.451 / 2.544` | `2.151` (`6/12`) | `3.367` (`6/6`) | `16.8s` | `0.80s` |
| `wobble` | Per-Star Fit (15 ord) | Bedell+2019 | `2.500 / 2.568` | `2.512` (`3/12`) | `3.583` (`4/6`) | `31.4s` | `7.63s` |
| `CCF_Linear_Decorr` | Per-Star Fit (15 ord) | HARPS DRS FWHM/BIS/Contrast | `2.246 / 1.992` | `2.552` (`7/12`) | `3.009` (`4/6`) | `40.0s` | `1.58s` |
| `SCALPELS` | Per-Star Fit (15 ord) | Collier Cameron+2021 | `2.193 / 1.980` | `2.330` (`6/12`) | `3.478` (`4/6`) | `40.1s` | `1.58s` |
| `FF_Prime` | Per-Star Fit (CaHK+`dS/dt`) | Aigrain+2012 | `1.486 / 2.328` | `2.310` (`6/12`) | `4.054` (`4/6`) | `27.4s` | `1.00s` |
| `YARARA_Lite` | Per-Star Fit (`r₀` PCA) | Cretignier+2020/2021 | `2.205 / 2.380` | `2.222` (`4/12`) | `3.411` (`4/6`) | `33.1s` | `1.21s` |
| `Multidim_GP_CCF` | Per-Star GP (FWHM/BIS) | Rajpaul+2015 | `2.170 / 2.418` | `2.528` (`5/12`) | `2.814` (`4/6`) | `55.5s` | `7.54s` |
| **`PRISM_RV_v9_moe`** | **Zero-Shot (21p optical)** | This work (optical) | **`2.111 / 2.231`** | **`1.888` (`9/12`)** | **`3.064` (`6/6`)** | **`18.2s`** | **`0.56s`** |
| **`PRISM_RV_v95`** | **Zero-Shot (24p +CaHK BG)** | This work (default) | **`1.862 / 2.047`** | **`1.860` (`9/12`)** | **`3.051` (`6/6`)** | **`19.1s`** | **`0.56s`** |
| **`PRISM_RV_v95_EB`** | **1-DOF EB Gain (24p)** | This work + EB `γ_star` | **`1.628 / 1.871`** | **`1.864` (`9/12`)** | **`3.014` (`6/6`)** | **`19.1s`** | **`0.95s`** |
| **`PRISM_RV_MOGP`** | **Stage 2 MOGP (train→test)** | This work + Rajpaul+2015 | **`1.807 / 1.915`** | **`2.151` (`7/12`)** | **`2.702` (`5/6`)** | **`24.0s`** | **`1.91s`** |

*\*Public DACE 69-order CCF RVs are published for the HARPS-N Solar Cycle; on the 18 ESO HARPS stars, the 15-order CCF DRS workflow is evaluated by `CCF_Linear_Decorr`.*

Key takeaways:
- **Zero-shot generalization vs. per-star overfitting:** On the 12 held-out quiet HARPS standards (`N = 30–60` train epochs), every per-star-fitted traditional method overfits its finite training split and degrades median RMS below raw `SERVAL` (`2.158 m/s`). Zero-shot `PRISM-RV v9.5` lowers median RMS to **`1.860 m/s` (`9/12` wins)** while running in **`0.56 s/star`** on CPU (`~1.8×` faster than `SERVAL`, `~2.8×` faster than `SCALPELS`/`CCF`, and `~13.5×` faster than `wobble` and `Multidim_GP_CCF`).
- **Unseen multi-planet hosts & Stage 2 MOGP:** Pairing `PRISM-RV` with Stage 2 Multi-Output GP (`PRISM_RV_MOGP`) achieves the lowest mean residual RMS on the 6 unseen multi-planet hosts (`2.702 m/s` vs. `3.569 m/s` for `SERVAL` and `2.814 m/s` for `Multidim_GP_CCF`). Under zero-shot `v9.5`, `HD 69830` sharpens in FAP by `107×` (`1.47e-6 → 1.37e-8`) and `HD 38858` drops by `-29.5%` in residual RMS (`3.359 → 2.366 m/s`).
- **Zero-shot VLT ESPRESSO (`R = 140,000`) transfer:** Evaluated across 8 unseen public ESO VLT ESPRESSO targets without any ESPRESSO training epochs (full per-star table in `benchmarks/results/BENCHMARK_REPORT.md`), `PRISM-RV v9.5` lowers post-fit scatter across all 8 stars (`1.184–6.818 m/s` residual RMS vs. `1.668–7.001 m/s` raw MAD) and sharpens GLS detections on `HD 119850` (`2.28e-5 → 4.68e-7`, `49×` sharper), `CD-34 1169` (`1.69e-7 → 1.29e-8`, `13×` sharper), and `HD 102365` (`1.11e-11 → 3.68e-12`), alongside `HD 72673` (`1.886 m/s` residual RMS, `MOGP ΔBIC = -66.6`).

### 3.3 Physical Interpretability of the Learned 24 Parameters
Without any astrophysical priors on spectral-type scaling, `PRISM-RV v9.5` independently converged to textbook stellar convection and chromospheric physics (Panel D):
- **G/Sun Expert (`c_2 = 0`):** Strong chromospheric and convective-blueshift weights (`cahk_rel_S = +0.734`, `core_fill_in = -0.488`, `v_shallow - v_deep = +0.438`, `depth_mean = +0.436`, `chrom_rv_slope = -0.310`).
- **K-Dwarf Expert (`c_3 = +1`):** Automatically damped to ~25–40% of solar amplitudes (`cahk_rel_S = +0.188`, `v_shallow - v_deep = +0.171`, `core_fill_in = -0.162`), matching 3D MHD convection expectations and cutting `HD 40307` (`K2.5V`) residual RMS from `2.347` to `2.114 m/s`.
- **F-Star Expert (`c_1 = -1`):** Strongly damped across all photospheric moments (`-0.096` to `+0.172`), avoiding noise amplification on broader-lined F stars (`HD 4307`).
- **Monotonic SNR Wiener Gate:** Smoothly scales down weights on lower-SNR archive exposures (`a = 0.787`, `softplus(a) = 1.162`, `b = -0.791`, scalar bias `b_0 = +0.060 m/s`) while preserving full activity correction on high-SNR data.

---

## 4. Zero-Shot Blind Archive Sweeps & Candidate Vetting

Deployed in `scripts/hunt_exoplanets.py` across 79 unconfirmed ESO HARPS and VLT ESPRESSO stars (excluding NASA `pscomppars` hosts), `PRISM-RV` ran at `~2 s/star` with **zero annual-alias false alarms** (all reported masses are minimum masses `M_p sin i`, and all periodogram significances are Baluev analytic GLS FAPs):
- **Blind Rediscoveries of Real HARPS Exoplanets Absent from NASA `pscomppars`:** `HD 114853 b` (`74.2 d`, `M_p sin i = 11.9 M⊕`), `HD 150433 b` (`1,017 d`, `51.7 M⊕`, `FAP = 9.99 × 10⁻¹⁵`, `2.94×` sharper than `SERVAL`), and `HD 215456 c` (`2,069 d`, `79.1 M⊕`, `FAP = 4.40 × 10⁻⁶`, `3.3×` sharper than `SERVAL`).
- **Strong Unconfirmed Candidate Flagged (`HD 125881`):** Across `76` public ESO HARPS spectra (`2004–2013`, `52` nightly bins) using two-pass template alignment, `PRISM-RV v9.5` yields a coherent circular Keplerian signal at `P = 37.013 d` (`K = 5.44 m/s`, `M_p sin i = 28.4 M⊕`; `37.001 d`, `28.7 ± 3.5 M⊕` in unclipped multi-archive refinement) with Baluev `FAP = 3.89 × 10⁻⁷` (`3.45 × 10⁻¹⁵` unbinned), `5,000`-trial permutation `FAP < 2.00 × 10⁻⁴` (`0/5,000`), discrete window-function peak at `366.05 d` (`W = 0.728`), `9.2 yr` split-half phase coherence `Δφ = 6.3°` (vs. `27.0°` at the `55.49 d` `3:2` alias), blue/red achromaticity `K_blue / K_red = 0.97` (`Δφ = 8.8°`), flat activity across all `7` indicators, `ΔBIC = -41.0` vs. null (`-2.0` vs. single-output QP-GP; `-6.3` / `-29.5` in Rajpaul+2015 MOGP), Gaia DR3 `RUWE = 0.903`, and `< 200 ppm` non-transit limits across 6 TESS sectors.
- **Activity Suppression:** Suppressed `HD 20807`'s `2,500 d` magnetic cycle by `20×` relative to `SERVAL`.

---

## 5. Design Scope & Verification

1. **Deliberate Single-Epoch Stage 1 (`90°`-Phase-Shifted Spot Term via Stage 2 MOGP):** `PRISM-RV` is deliberately designed as a single-epoch spectral model: by removing in-phase facular convective blueshift (`∝ I(t)`) independently at each exposure, Stage 1 remains strictly invariant to uneven archive sampling and multi-season cadence gaps. Modeling the `90°`-phase-shifted rotational starspot term (`∝ dI/dt`) is intentionally deferred to Stage 2 temporal GP inference (`PRISM_RV_MOGP`, Rajpaul et al. 2015) only when cadence supports it (e.g., dense campaigns and individual candidate vetting).
2. **Verification:** Exact Doppler-gauge invariance (`< 0.05 m/s` under arbitrary injected shifts), exact BERV invariance (`< 10⁻⁶`), `Ca II H&K` fallback behavior, two-pass template alignment, epoch outlier screening, and permutation bootstrap FAP / window-function checks are verified by `tests/test_prism_rv.py` (`pytest`).
