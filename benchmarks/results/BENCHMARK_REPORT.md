# PRISM-RV vs. Traditional EPRV Algorithms — Full Benchmark Report

All methods evaluated on identical chronological splits (`>= 30 d` quarantine gaps) on `F:\prism-rv-cache`.

| Algorithm | Mode | Reference | Solar Cycle 25 Val / Test (m/s) | 12 Quiet HARPS Median (Wins) | 6 Unseen Hosts Mean Resid (Wins) | Sun Time | Mean HARPS Time/Star |
|---|---|---|---:|---:|---:|---:|---:|
| `Geneva_DACE_CCF` | Observatory DRS (69 ord) | Mayor+2003 / DACE | `2.402 / 2.548` | — | — | — | — |
| `SERVAL` | Unsupervised (15 ord) | Zechmeister+2018 | `2.492 / 2.567` | `2.158` (`0/12`) | `3.569` (`0/6`) | `27.4s` | `1.00s` |
| `LBL` | Unsupervised (15 ord) | Dumusque 2018 / Artigau+2022 | `2.451 / 2.544` | `2.151` (`6/12`) | `3.367` (`6/6`) | `16.8s` | `0.80s` |
| `wobble` | Per-Star Fit (15 ord) | Bedell+2019 | `2.500 / 2.568` | `2.512` (`3/12`) | `3.583` (`4/6`) | `31.4s` | `7.63s` |
| `CCF_Linear_Decorr` | Per-Star Fit (15 ord) | HARPS DRS FWHM/BIS/Contrast | `2.246 / 1.992` | `2.552` (`7/12`) | `3.009` (`4/6`) | `40.0s` | `1.58s` |
| `SCALPELS` | Per-Star Fit (15 ord) | Collier Cameron+2021 | `2.193 / 1.980` | `2.330` (`6/12`) | `3.478` (`4/6`) | `40.1s` | `1.58s` |
| `FF_Prime` | Per-Star Fit (CaHK+dS/dt) | Aigrain+2012 | `1.486 / 2.328` | `2.310` (`6/12`) | `4.054` (`4/6`) | `27.4s` | `1.00s` |
| `YARARA_Lite` | Per-Star Fit (r0 PCA) | Cretignier+2020/2021 | `2.205 / 2.380` | `2.222` (`4/12`) | `3.411` (`4/6`) | `33.1s` | `1.21s` |
| `Multidim_GP_CCF` | Per-Star GP (FWHM/BIS) | Rajpaul+2015 | `2.170 / 2.418` | `2.528` (`5/12`) | `2.814` (`4/6`) | `55.5s` | `7.54s` |
| **`PRISM_RV_v9_moe`** | **Zero-Shot (21p optical)** | PRISM-RV (optical) | **`2.111 / 2.231`** | **`1.888` (`9/12`)** | **`3.064` (`6/6`)** | **`18.2s`** | **`0.56s`** |
| **`PRISM_RV_v95`** | **Zero-Shot (24p +CaHK BG)** | PRISM-RV (default) | **`1.862 / 2.047`** | **`1.860` (`9/12`)** | **`3.051` (`6/6`)** | **`19.1s`** | **`0.56s`** |
| **`PRISM_RV_v95_EB`** | **1-DOF EB Gain (24p)** | PRISM-RV + EB gamma | **`1.628 / 1.871`** | **`1.864` (`9/12`)** | **`3.014` (`6/6`)** | **`19.1s`** | **`0.95s`** |
| **`PRISM_RV_MOGP`** | **Stage 2 MOGP (train->test)** | PRISM-RV + Rajpaul+2015 | **`1.807 / 1.915`** | **`2.151` (`7/12`)** | **`2.702` (`5/6`)** | **`24.0s`** | **`1.91s`** |
