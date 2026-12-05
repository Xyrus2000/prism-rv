# PRISM-RV: A 24-Parameter Physics-Guided Bounded-Gate Mixture of Spectral-Type Linear Experts for Zero-Shot Extreme-Precision Radial Velocities

**Standalone Technical Report (`prism_rv/model.py`)**

---

## Abstract

We introduce **`PRISM-RV`** (*Physics-guided Radial-velocity Invariant Spectral Model*), a **24-parameter** (`21`-parameter optical-only), zero-shot radial velocity (RV) activity-mitigation model for high-resolution optical echelle spectrographs (`HARPS`, `HARPS-N`, `ESPRESSO`). Starting from an exact `float64` Gauss–Newton Doppler-gauge-invariant residual `r₀ = shift(F_deblazed, -v₀) - s₀` around a frozen stellar template `s₀`, `PRISM-RV` extracts **six closed-form, all-order physical line-shape moments**—blue-to-red chromatic RV slope, mean line depth, line width (`∂²s₀/∂v²`), Gram–Schmidt-orthogonalized bisector asymmetry (`∂³s₀/∂v³ ⊥ ∂s₀/∂v`), shallow-minus-deep convective-blueshift gradient (`v_shallow - v_deep`), and deep-core chromospheric fill-in—optionally augmented with the **instrument-independent fractional `Ca II H&K` S-index** (`(S - S_med) / S_med`), and predicts the activity-induced velocity shift via a **Bounded RBF-Softmax Mixture of 3 Spectral-Type Linear Experts (`[F, G/Sun, K]`)** modulated by a **monotonic `sigmoid(log SNR)` Wiener gate**.

Controlled ablations across 17 quiet HARPS standards (`846` epochs) and a 10-year public DACE HARPS-N Solar Cycle dataset (`2015–2025`, `1,767` spectra) demonstrate *why* this compact architecture decisively outperforms both `42k–1.35M`-parameter scale-causal 1D convolutional pyramids and `XGBoost` decision trees: (1) exact full-resolution velocity derivatives preserve `4–9`-pixel photospheric line-core distortions that `64`-pixel multiscale pooling smears out; (2) bounded spectral-type and SNR gates eliminate linear extrapolation blowup on extreme F/K stars; and (3) strict linearity in the physical observables preserves amplitude extrapolation from Solar Minimum (`2015–2021`) into Solar Cycle 25 Maximum (`2023–2025`), where tree models clamp flat. Trained once jointly on 18 stars (`~33 s`, zero per-star refitting, zero `v_sys` alignment, `< 0.05 m/s` Doppler-gauge closure), a single **`PRISM-RV v9.5 (+Ca II H&K)`** checkpoint slashes held-out Solar Cycle 25 RMS to **`1.859 m/s` (val, `-25.4%`) / `2.061 m/s` (test, `-19.7%` vs. `SERVAL`, `-19.1%` vs. 69-order Geneva CCF)**, lowers median RMS across 12 held-out quiet HARPS standards (`2.006` vs. `2.072 m/s`), and sharpens planet detections on unseen multi-planet hosts (`HD 69830` FAP `107×` sharper; `HD 38858` `-29.5%` residual RMS).

---

## 1. Scientific Motivation: Why 24 Physics Parameters Beat 1.35M Neural Parameters on EPRV

High-resolution (`R = 115,000–140,000`) optical EPRV spectroscopy measures sub-m/s Keplerian planetary tugs amidst `1–5 m/s` stellar magnetic activity jitter driven by two primary physical mechanisms:
1. **Convective blueshift suppression in magnetic faculae/plages** (~80% of solar-type RV jitter): shallow absorption lines (`0.03 < 1 - s₀ < 0.35`, forming deep in the photosphere) experience strong convective blueshift suppression, while deep line cores (`1 - s₀ > 0.60`, forming higher) experience chromospheric fill-in and much weaker convective shifts.
2. **Cool starspots and Zeeman/line-shape distortions:** wavelength-dependent spot contrast creates a blue-to-red chromatic RV slope (`v_blue - v_red`), symmetric line broadening (`∂²s₀/∂v²`), and antisymmetric bisector skew (`∂³s₀/∂v³`).

Across a systematic 9-stage ablation (`v2 → v9.5`) on real ESO HARPS and HARPS-N Solar archives, we observed three structural lessons:
- **Scale mismatch of coarse neural pyramids:** `42k–1.35M`-parameter multiscale 1D convolutional pyramids pool residuals into `64`-pixel (`52 km/s`) patches, smearing out `4–9`-pixel (`3–7 km/s`) photospheric line-core distortions while memorizing finite training sets (`tr_rms = 0.022 m/s` vs. `test_rms = 2.566 m/s` on the Sun).
- **Linear `T_eff` extrapolation vs. tree leaf-clamping:** Unbounded linear interactions `z_teff · x` blow up on cool K-dwarf / hot F-star edges (`HD 40307`, `HD 4307`), while gradient-boosted trees (`XGBoost`) eliminate `T_eff` blowup but clamp flat when extrapolating from Solar Minimum (`2015–2021`) to Solar Cycle 25 Maximum (`2023–2025`).
- **The exact mathematical sweet spot:** A **varying-coefficient / bounded-gate mixture of linear experts**—bounded nonlinear gating in `(z_teff, SNR)` combined with strict linearity in the physical activity observables `x(t)`.

---

## 2. Architecture & Exact Mathematical Formulation

### 2.1 Exact `float64` Doppler-Gauge-Invariant Stem
For each target star, we compute a frozen reference template `s₀(o, l)` (`nanmedian` across valid epochs, `requires_grad=False`) on `15` clean optical orders (`4200–6012 Å`, `8192 px/order`) in uniform `ln λ`. After polynomial deblazing, two iterations of `4σ`-clipped `float64` Fourier-phase Gauss–Newton alignment yield the baseline shift `v₀(t)` (`< 1 cm/s` closure). Shifting back by `-v₀(t)` yields the **exact Doppler-gauge-invariant residual**:

```text
r₀(o, l, t) = shift_float64(F_deblazed(o, l, t), -v₀(t)) - s₀(o, l)
```

Under any injected planetary Doppler shift `v_pl(t)`, `v₀ → v₀ + v_pl` while `r₀` is **mathematically unchanged** (`r₀ → r₀`), guaranteeing zero planetary signal absorption by construction.

### 2.2 Seven Closed-Form Physical Observables (`v_sys`-Invariant)
From the star's own frozen template `s₀`, we compute exact velocity derivatives `d₁ = ∂s₀/∂v`, `d₂ = ∂²s₀/∂v²`, Gram–Schmidt-orthogonalized third derivative `d₃_orth = d₃ - (<d₃, d₁>/<d₁, d₁>) d₁` (strictly orthogonal to Doppler shift), and line-depth profile `d₀ = 1 - s₀`. Using `4σ`-clipped inverse-variance projections across all `~120,000` spectral pixels, we extract **6 ultra-high-SNR optical observables** plus **1 chromospheric observable**:

1. **`chrom_rv_slope`**: Blue-to-red linear gradient of per-order RV residuals `v_o - v₀` across the 15 orders (cool starspot contrast; identically `0` for achromatic planets).
2. **`depth_mean`**: All-order projection `<r₀, d₀> / <d₀, d₀>` (effective temperature / line contrast).
3. **`fwhm_mean`**: All-order projection `<r₀, d₂> / <d₂, d₂> × 10⁻⁶` (Zeeman / PSF line broadening).
4. **`bis_mean`**: All-order projection `<r₀, d₃_orth> / <d₃_orth, d₃_orth> × 10⁻⁹` (convective-blueshift bisector asymmetry).
5. **`v_shallow - v_deep`**: Weighted RV difference between shallow-line pixels (`0.03 ≤ 1 - s₀ < 0.35`) and deep-line pixels (`1 - s₀ ≥ 0.35`) — **Pearson `r = +0.763`** with 10-year official Geneva solar RV while strictly `0` for any planet.
6. **`core_fill_in`**: Contrast difference between deep line cores (`1 - s₀ ≥ 0.60`) and very shallow lines (`0.03 ≤ 1 - s₀ < 0.18`) — **Pearson `r = -0.809`** with 10-year official Geneva solar RV.
7. **`cahk_rel_S` (`v9.5`)**: Instrument-independent fractional Mount Wilson `Ca II H&K` S-index variation `(S - S_med) / S_med` (`3933.66 / 3968.47 Å` over `V/R` continuum bands, clipped to `[-1, +1]`) — **Pearson `r = +0.876`** with 10-year official Geneva solar RV. When `Ca II H&K` coverage is absent, `PRISM-RV` automatically falls back to the 6-feature `v9-moe` checkpoint.

All features are **100% independent of systemic velocity `v_sys`** (no rest-frame shifting required) and explicitly exclude `BERV` (eliminating annual/harmonic leakage). Each star's optical features are median-centered and standardized by the global training scale `f_scale`, then Winsorized to `[-5σ, +5σ]` to guard against corrupted archive exposures.

### 2.3 Bounded-Gate Mixture of 3 Spectral-Type Linear Experts (`24` Parameters)
An automatic spectral-type proxy is computed directly from the frozen template's mean absorption depth, `z_teff = clip((mean(1 - s₀) - 0.12) / 0.05, -2.5, +2.5)` (`F` stars `< 0`, Solar `G2V ≈ 0`, `K` dwarfs `> 0`), and routed through three fixed smooth RBF centers `c = [-1.0, 0.0, +1.0]` (`σ = 0.75`):

```text
p_k(z_teff) = softmax_k( -0.5 * ((z_teff - c_k) / 0.75)^2 )     # bounded in [0, 1]
g(SNR)      = sigmoid( softplus(a) * (ln(SNR / 150) - b) )      # monotonic in (0, 1)
w_eff(star) = g(SNR) * sum_{k=1..3} p_k(z_teff) * w_k           # 3 x 7 = 21 weights
dv_act(t)   = w_eff(star) · clip(x(t) / f_scale, -5, +5) + b_0  # strictly linear in x(t)
v_hat(t)    = v₀(t) - dv_act(t)
```

Total trainable parameters: `21` expert weights + `2` SNR gate parameters + `1` scalar bias = **`24` parameters** (`21` parameters in the optical-only `v9-moe` fallback). Trained jointly via exact L-BFGS Huber–Ridge optimization (`50%` weight on 17 quiet HARPS standards `845` train epochs + `50%` weight on 2015–2021 HARPS-N Sun `1,149` train epochs) with hierarchical expert shrinkage `α ||w_mean||² + λ_diff ∑||w_k - w_mean||²` in `~33 s`.

---

## 3. Comprehensive Model Comparison & Benchmarks

![PRISM-RV Multi-Benchmark Comparison](figures/prism_rv_benchmarks.png)

### 3.1 Full Architecture Evolution Across All Three Real-Data Benchmarks

All models below are evaluated zero-shot on identical chronological splits (`≥ 30 d` quarantine gaps): (1) **10-Year HARPS-N Solar Cycle** (`train 2015–2021`, `val 2021–2023`, `test 2023–2025` Solar Cycle 25 Max, `1,767` spectra, exact `v_true = 0`); (2) **12 Held-out Quiet HARPS Standards** (`test` splits); and (3) **6 100%-Unseen Real HARPS Exoplanet Hosts** (`HD 10180`, `HD 69830`, `HD 40307`, `HD 157172`, `HD 114853 b`, `HD 38858`):

| Model | Trainable Params | Rest-Frame Needed? | Solar Cycle 25 Val / Test RMS | 12 Quiet HARPS Median (Wins) | 6 Unseen Hosts Won vs. `SERVAL` | Notes |
|---|---:|---|---:|---:|---:|---|
| **`SERVAL`** (15 clean ord) | — | No | `2.492 / 2.567 m/s` | `2.072 m/s` | baseline | Classical template matching |
| **Geneva DACE CCF** (69 ord) | — | No | `2.402 / 2.548 m/s` | — | — | Official observatory DRS |
| `v2` (2-star pyramid) | `~1.2M` | No | — | `2.136 m/s` | `3/6` | First BERV-leak-free transfer |
| `v3` (17-star pyramid) | `~1.2M` | No | — | `2.155 m/s` | `5/6` | Overfits late (`val 1.92 → 2.22`) |
| `v4` (frozen basis) | `~200k` | No | — | `2.104 m/s` | `4/6` | Stable, but `loss_rv` stalled |
| `v5` (rest-frame) | `857k` | Yes (`≤0.01 px`) | — | `2.159 m/s` | `3/6` | `loss_fwd` `4.2×` lower, still overfit |
| Solar Causal Pyramid (unreg/reg) | `42k–1.35M` | Yes | `2.474–2.494 / 2.565–2.566` | — | — | Memorized train (`0.022 m/s`) |
| `v6` (17-star linear) | `28` | No | `2.307 / 2.515 m/s` | `2.062 m/s` (`10/12`) | `6/6` | Clean sweep on quiet HARPS |
| `v7-pure` (18-star lin) | `7` | No | `2.435 / 2.507 m/s` | `2.047 m/s` (`8/12`) | `5/6` | Safe global linear baseline |
| `v8-xgb` (30 trees) | `~450` leaves | No | `2.316 / 2.369 m/s` | `2.025 m/s` (`7/12`) | `4/6` | Fixed K-dwarf `T_eff`, clamped Solar Max |
| **`PRISM-RV v9-moe` (Optical)** | **`21`** | **No** | **`2.110 / 2.231 m/s`** (`-13.1%` vs `SERVAL`, `-12.4%` vs CCF) | **`2.019 m/s`** (`8/12` + `3` ties) | **`5/6`** (`8.6×`–`3,013×` sharper FAP) | Best optical-only (`4200–6012 Å`) zero-shot model |
| **`PRISM-RV v9.5` (+`Ca II H&K`)** | **`24`** | **No** | **`1.859 / 2.061 m/s`** (**`-25.4%` val / `-19.7%` test** vs `SERVAL`, `-19.1%` vs CCF) | **`2.006 m/s`** (`8/12`) | **`4/6`** (`HD 69830` **`107×`** sharper FAP, `HD 38858` **`-29.5%`**) | **Best overall unified zero-shot model** (`r = +0.876` on Sun) |
| *`v6.5` Solar-Tuned Ceiling*\* | `46` | No | *`1.671 / 1.950 m/s`* (`-33% / -24%`) | — | — | *Single-star upper bound (`N=1,149`)* |

### 3.2 Physical Interpretability of the Learned 24 Parameters
Without any astrophysical priors on spectral-type scaling, `PRISM-RV v9.5` independently converged to textbook stellar convection and chromospheric physics (Panel D):
- **G/Sun Expert (`z = 0`):** Strong chromospheric and convective-blueshift weights (`Ca II H&K Rel. S = +0.734`, `core_fill_in = -0.474`, `v_shallow - v_deep = +0.440`, `depth_mean = +0.439`, `chrom_rv_slope = -0.340`).
- **K-Dwarf Expert (`z = +1`):** Automatically damped to ~25–40% of solar amplitudes (`Ca II H&K = +0.188`, `v_shallow - v_deep = +0.172`, `core_fill_in = -0.167`), matching 3D MHD simulations of cooler K-dwarf atmospheres and cutting `HD 40307` (`K2.5V`) residual RMS from `2.35` to `2.11 m/s`.
- **F-Star Expert (`z = -1`):** Strongly damped across all photospheric moments (`-0.100` to `+0.172`), avoiding noise amplification on broader-lined F stars (`HD 4307`).
- **Monotonic SNR Wiener Gate:** Smoothly scales down weights on lower-SNR archive exposures while preserving full activity correction on high-SNR data.

---

## 4. Zero-Shot Blind Archive Sweeps (79 Unconfirmed HARPS & ESPRESSO Stars)

Deployed in `scripts/hunt_exoplanets.py` across 79 unconfirmed ESO HARPS and VLT ESPRESSO stars (excluding NASA `pscomppars` hosts), `PRISM-RV` ran at ~2 s/star with **zero annual-alias false alarms**:
- **Blind Rediscoveries of Real HARPS Exoplanets Absent from NASA `pscomppars`:** `HD 114853 b` (`74.2 d`, `11.9 M⊕`), `HD 150433 b` (`1,017 d`, `51.7 M⊕`, `FAP = 9.99 × 10⁻¹⁵`, `2.94×` sharper than `SERVAL`), and `HD 215456 c` (`2,069 d`, `79.1 M⊕`, `FAP = 4.40 × 10⁻⁶`, `3.3×` sharper than `SERVAL`).
- **Strong Unconfirmed Candidate Flagged:** `HD 125881` (`HIP 70459`, `G2V`, `P = 37.009 d`, `29.2 M⊕`, `FAP = 2.52 × 10⁻¹⁵`, `Δφ = 8.2°` over `9.2 yr`, flat in all 7 activity lines, Gaia `RUWE = 0.903`, non-transiting in 6 TESS sectors).
- **Activity Suppression & Clean Rejections:** Suppressed `HD 20807`'s `2,500 d` magnetic cycle by `20×` relative to `SERVAL`, flagged `HD 40397` (`corr_FWHM = -0.62`), and paired with Stage 2 Quasi-Periodic Rotation GP vetting to cleanly reject `CD-34 1169` (`P_rot = 45.3 d`) and `HD 125072` (`P_rot = 42.3 d`).

---

## 5. Honest Limitations & Verification

1. **Single-Epoch Ceiling (`90°`-Phase-Shifted Spot Term):** As a single-epoch spectral model, `PRISM-RV` removes in-phase facular convective blueshift (`∝ I(t)`) but cannot capture the `90°`-phase-shifted rotational starspot term (`∝ dI/dt`), which should be handled by Stage 2 temporal GP modeling when vetting individual candidates.
2. **Verification:** Exact Doppler-gauge invariance (`< 0.05 m/s` under arbitrary injected shifts), exact BERV invariance (`< 10⁻⁶`), and `Ca II H&K` fallback behavior are verified by `tests/test_prism_rv.py` (`pytest`).
