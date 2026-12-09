# CARMENES DR1 PRISM-RV-VISNIR Benchmark Report

27-parameter `PRISM-RV-VISNIR` (6 photospheric/Zeeman moments + fractional `H-alpha` + `Ca II IRT`, 3 cool-star experts) trained on chronological train splits of `train_quiets` and evaluated strictly out-of-sample.

| Split | Metric | SERVAL | LBL | CCF_Linear_Decorr | SCALPELS | YARARA_Lite | PRISM_RV_VISNIR | PRISM_RV_VISNIR_EB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `train_quiets` (10) | OOS Test RMS (m/s) | 6.701 | 45.379 | 8.368 | 8.700 | 8.532 | 5.511 | 6.658 |
| `heldout_quiets` (3) | OOS Test RMS (m/s) | 8.182 | 35.911 | 7.911 | 7.527 | 8.106 | 7.954 | 7.914 |
| `heldout_hosts` (3) | Pre-whitened Resid RMS (m/s) | 8.441 | 18.580 | 7.911 | 8.414 | 7.644 | 6.841 | 6.724 |
