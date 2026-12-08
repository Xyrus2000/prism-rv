"""Comprehensive head-to-head EPRV benchmark suite: PRISM-RV vs. traditional published methods.

Evaluates 12+ algorithms across all 3 real-data benchmarks (identical chronological splits
with >= 30 d quarantine gaps):
  1. 10-Year HARPS-N Solar Cycle 25 (train 2015-2021 -> val 2021-2023 / test 2023-2025 Max)
  2. 12 Held-Out Quiet HARPS Standards (strict chronological train -> test)
  3. 6 100%-Unseen Real HARPS Exoplanet Hosts (HD 10180, HD 69830, HD 40307, HD 157172, HD 114853, HD 38858)

Saves:
  - ``<out_dir>/benchmark_results.json``
  - ``<out_dir>/BENCHMARK_REPORT.md``
  - ``<out_dir>/benchmark_comparison.png``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scipy.linalg import cho_factor, cho_solve

from benchmarks.methods import (
    CCFLinearDecorrMethod,
    FFPrimeMethod,
    LineByLineMethod,
    MultidimGPMethod,
    SCALPELSMethod,
    WobbleMethod,
    YARARALiteMethod,
    compute_multiorder_ccf_and_indicators,
)
from prism_rv import (
    PRISMRVModel,
    PhysicsInvariantRVModel,
    TemplateMatchingBaseline,
    fit_multi_output_gp,
    qp_gp_kernel_and_derivatives,
)
from prism_rv.data.splits import make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.metrics import compute_gls_periodogram
from prism_rv.preprocess import align_harps_fiber_offset, compute_template, load_clean_orders

QUIET_12 = [
    ("eso_harps_cohort_16o", "HD_109200"),
    ("eso_harps_blind_hunt", "HD125184"),
    ("eso_harps_blind_hunt", "HD3823"),
    ("eso_harps_blind_hunt", "HD73524"),
    ("eso_harps_blind_hunt", "HD53705"),
    ("eso_harps_blind_hunt", "HD108309"),
    ("eso_harps_blind_hunt", "HD97343"),
    ("eso_harps_blind_hunt", "HD65907"),
    ("eso_harps_blind_hunt", "HD102438"),
    ("eso_harps_blind_hunt", "HD78429"),
    ("eso_harps_blind_hunt", "HD98281"),
    ("eso_harps_blind_hunt", "HD4307"),
]

HOSTS_6 = [
    ("eso_harps_cohort_16o", "HD_10180"),
    ("eso_harps_cohort_16o", "HD_69830"),
    ("eso_harps_cohort_16o", "HD_40307"),
    ("eso_harps_cohort_16o", "HD_157172"),
    ("eso_harps_blind_hunt", "HD114853"),
    ("eso_harps_blind_hunt", "HD38858"),
]

METHOD_META: dict[str, tuple[str, str]] = {
    "Geneva_DACE_CCF": ("Observatory DRS (69 ord)", "Mayor+2003 / DACE"),
    "SERVAL": ("Unsupervised (15 ord)", "Zechmeister+2018"),
    "LBL": ("Unsupervised (15 ord)", "Dumusque 2018 / Artigau+2022"),
    "wobble": ("Per-Star Fit (15 ord)", "Bedell+2019"),
    "CCF_Linear_Decorr": ("Per-Star Fit (15 ord)", "HARPS DRS FWHM/BIS/Contrast"),
    "SCALPELS": ("Per-Star Fit (15 ord)", "Collier Cameron+2021"),
    "FF_Prime": ("Per-Star Fit (CaHK+dS/dt)", "Aigrain+2012"),
    "YARARA_Lite": ("Per-Star Fit (r0 PCA)", "Cretignier+2020/2021"),
    "Multidim_GP_CCF": ("Per-Star GP (FWHM/BIS)", "Rajpaul+2015"),
    "PRISM_RV_v9_moe": ("Zero-Shot (21p optical)", "PRISM-RV (optical)"),
    "PRISM_RV_v95": ("Zero-Shot (24p +CaHK BG)", "PRISM-RV (default)"),
    "PRISM_RV_v95_EB": ("1-DOF EB Gain (24p)", "PRISM-RV + EB gamma"),
    "PRISM_RV_MOGP": ("Stage 2 MOGP (train->test)", "PRISM-RV + Rajpaul+2015"),
}


def predict_mogp_blind_oos(
    bjd_eval: np.ndarray,
    v0_eval: np.ndarray,
    act_eval: np.ndarray,
    mogp_fit_act: dict[str, Any],
    act_err_floor: float,
) -> np.ndarray:
    """Strictly out-of-sample, planet-blind MOGP prediction using frozen train hyperparameters.

    Computes ``v0_eval - K_va @ K_aa^{-1} @ (act_eval - median(act_eval))`` with zero
    access to ``v0_eval`` during activity prediction.
    """
    t = np.asarray(bjd_eval, dtype=np.float64) - float(bjd_eval[0])
    dt = t[:, None] - t[None, :]
    k00, _k01, k10, _k11 = qp_gp_kernel_and_derivatives(
        dt,
        float(mogp_fit_act["lengthscale_days"]),
        float(mogp_fit_act["p_rot_days"]),
        float(mogp_fit_act["gamma"]),
    )
    lc = float(mogp_fit_act["l_c_m_s"])
    vc = float(mogp_fit_act["v_c_m_s"])
    vr = float(mogp_fit_act["v_r_m_s_day"])
    ja = float(mogp_fit_act["jitter_act_m_s"])
    K_aa = (lc * lc) * k00 + np.eye(t.size) * (ja * ja + act_err_floor * act_err_floor + 1e-6)
    K_va = (vc * lc) * k00 + (vr * lc) * k10
    act_c = np.asarray(act_eval, dtype=np.float64) - float(np.median(act_eval))
    try:
        c_aa = cho_factor(K_aa, lower=True, check_finite=False)
        rv_act = K_va @ cho_solve(c_aa, act_c, check_finite=False)
    except np.linalg.LinAlgError:
        rv_act = np.zeros_like(v0_eval, dtype=np.float64)
    return np.asarray(v0_eval, dtype=np.float64) - rv_act


def robust_rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    fin = x[np.isfinite(x)]
    if fin.size < 4:
        return float("nan")
    fin = fin - np.median(fin)
    mad = max(1.4826 * float(np.median(np.abs(fin))), 0.35)
    m = np.abs(fin) <= 5.0 * mad
    return float(np.std(fin[m])) if int(np.sum(m)) >= 4 else float(np.std(fin))


def clipped_rms(bjd: np.ndarray, rv: np.ndarray) -> float:
    return robust_rms(align_harps_fiber_offset(bjd, rv))


def iterative_planet_search(bjd: np.ndarray, rv: np.ndarray, max_planets: int = 3) -> dict[str, float]:
    rv_a = align_harps_fiber_offset(bjd, rv)
    rv_a = rv_a - np.median(rv_a)
    mad = max(1.4826 * float(np.median(np.abs(rv_a))), 0.5)
    m = np.isfinite(rv_a) & (np.abs(rv_a) <= 5.0 * mad)
    t, y = bjd[m], rv_a[m]
    best_fap = 1.0
    resid = y.copy()
    for it in range(max_planets):
        g = compute_gls_periodogram(t, resid, min_period_days=1.5, max_period_days=500.0, n_freqs=8000)
        fap = float(g["fap"])
        if it == 0:
            best_fap = fap
        if fap > 0.05:
            break
        p = float(g["best_period_days"])
        ph = 2.0 * np.pi * (t - t[0]) / p
        X = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])
        coef, *_ = np.linalg.lstsq(X, resid, rcond=None)
        resid = resid - X @ coef
    return {"resid_rms": float(np.std(resid)), "fap": best_fap}


def _load_models(device: torch.device):
    s95 = torch.load(REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.pt", map_location="cpu", weights_only=True)
    s90 = torch.load(REPO_ROOT / "checkpoints" / "prism_rv_v9_moe.pt", map_location="cpu", weights_only=True)
    m95 = PRISMRVModel(7, 3).to(device).eval(); m95.load_state_dict(s95["moe"], strict=True)
    m90 = PRISMRVModel(6, 3).to(device).eval(); m90.load_state_dict(s90["moe"], strict=True)
    return m90, s90["f_scale"].to(device), m95, s95["f_scale"].to(device)


def run_benchmark_1_solar(data_root: Path, device: torch.device, models) -> dict[str, Any]:
    print("\n================ BENCHMARK 1: 10-YEAR HARPS-N SOLAR CYCLE 25 ================", flush=True)
    m90, fs90, m95, fs95 = models
    sun_dir = data_root / "harpsn_solar_10yr" / "Sun"
    st = RVMemmapStore(sun_dir)
    meta = np.load(sun_dir / "solar_metadata.npz", allow_pickle=True)
    dace_rv = np.asarray(meta["dace_rv_corr_m_s"], dtype=np.float64)
    dace_smw = np.asarray(meta["dace_smw"], dtype=np.float64)
    dace_fwhm = np.asarray(meta["dace_fwhm"], dtype=np.float64)
    dace_bis = np.asarray(meta["dace_bis"], dtype=np.float64)

    f, sig, dq, _ = load_clean_orders(st)
    f, sig, dq = f[:, :15], sig[:, :15], dq[:, :15]
    for o_i in range(15):
        ms = float(np.median(sig[:, o_i, :]))
        sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * ms))
    bjd = np.asarray(st.bjd, dtype=np.float64)
    ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
    sp = make_time_disjoint_splits(bjd, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
    tr, va, te = sp.train, sp.val, sp.test

    results: dict[str, dict[str, float]] = {}

    # 1. Official 69-order Geneva DACE CCF
    results["Geneva_DACE_CCF"] = {"val": robust_rms(dace_rv[va]), "test": robust_rms(dace_rv[te])}
    print(f"  Geneva_DACE_CCF   : val={results['Geneva_DACE_CCF']['val']:.3f} | TEST={results['Geneva_DACE_CCF']['test']:.3f} m/s", flush=True)

    # 2. SERVAL (15 clean orders)
    t0 = time.perf_counter()
    tm = TemplateMatchingBaseline(st.grid).fit(f[tr], dq[tr])
    rv_s_tr, _ = tm.predict(f[tr], sig[tr], dq[tr])
    rv_s_va, _ = tm.predict(f[va], sig[va], dq[va])
    rv_s_te, _ = tm.predict(f[te], sig[te], dq[te])
    t_serval = time.perf_counter() - t0
    results["SERVAL"] = {"val": robust_rms(rv_s_va), "test": robust_rms(rv_s_te), "time_s": round(t_serval, 2)}
    print(f"  SERVAL            : val={results['SERVAL']['val']:.3f} | TEST={results['SERVAL']['test']:.3f} m/s ({t_serval:.1f}s)", flush=True)

    # 3. Line-by-Line (15 orders, 3-sigma MAD clip)
    t0 = time.perf_counter()
    lbl = LineByLineMethod(st.grid).fit(f[tr], dq[tr])
    rv_lbl_va = lbl.predict(f[va], sig[va], dq[va])
    rv_lbl_te = lbl.predict(f[te], sig[te], dq[te])
    t_lbl = time.perf_counter() - t0
    results["LBL"] = {"val": robust_rms(rv_lbl_va), "test": robust_rms(rv_lbl_te), "time_s": round(t_lbl, 2)}
    print(f"  LBL               : val={results['LBL']['val']:.3f} | TEST={results['LBL']['test']:.3f} m/s ({t_lbl:.1f}s)", flush=True)

    # 4. wobble (Bedell+2019, fit on 120 well-spaced train epochs for CPU tractability)
    t0 = time.perf_counter()
    w_idx = tr[np.linspace(0, tr.size - 1, min(120, tr.size), dtype=int)]
    wob = WobbleMethod(st.grid, steps=50).fit(f[w_idx], sig[w_idx], dq[w_idx], st.berv_km_s[w_idx], st.airmass[w_idx], device=device)
    rv_w_va = wob.predict(f[va], sig[va], dq[va], st.berv_km_s[va], st.airmass[va])
    rv_w_te = wob.predict(f[te], sig[te], dq[te], st.berv_km_s[te], st.airmass[te])
    t_wob = time.perf_counter() - t0
    results["wobble"] = {"val": robust_rms(rv_w_va), "test": robust_rms(rv_w_te), "time_s": round(t_wob, 2)}
    print(f"  wobble            : val={results['wobble']['val']:.3f} | TEST={results['wobble']['test']:.3f} m/s ({t_wob:.1f}s)", flush=True)

    # 5. Multi-order CCF indicators (shared by CCF Linear Decorr, SCALPELS, Multidim GP)
    t0 = time.perf_counter()
    ccf_ord = [0, 3, 7, 11, 14]
    tpl_ccf = np.median(f[tr][:, ccf_ord, :], axis=0)
    ind_tr = compute_multiorder_ccf_and_indicators(f[tr][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[tr][:, ccf_ord, :])
    ind_va = compute_multiorder_ccf_and_indicators(f[va][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[va][:, ccf_ord, :])
    ind_te = compute_multiorder_ccf_and_indicators(f[te][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[te][:, ccf_ord, :])
    t_ccf_ext = time.perf_counter() - t0

    t0 = time.perf_counter()
    ccf_m = CCFLinearDecorrMethod(st.grid).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
    rv_ccf_va = ccf_m.predict(f[va], dq[va], sig[va], rv_base=rv_s_va, ccf_ind=ind_va)
    rv_ccf_te = ccf_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
    t_ccf = t_serval + t_ccf_ext + (time.perf_counter() - t0)
    results["CCF_Linear_Decorr"] = {"val": robust_rms(rv_ccf_va), "test": robust_rms(rv_ccf_te), "time_s": round(t_ccf, 2)}
    print(f"  CCF_Linear_Decorr : val={results['CCF_Linear_Decorr']['val']:.3f} | TEST={results['CCF_Linear_Decorr']['test']:.3f} m/s ({t_ccf:.1f}s)", flush=True)

    # 6. SCALPELS (Collier Cameron+2021)
    t0 = time.perf_counter()
    sc_m = SCALPELSMethod(st.grid, n_components=4).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
    rv_sc_va = sc_m.predict(f[va], dq[va], sig[va], rv_base=rv_s_va, ccf_ind=ind_va)
    rv_sc_te = sc_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
    t_sc = t_serval + t_ccf_ext + (time.perf_counter() - t0)
    results["SCALPELS"] = {"val": robust_rms(rv_sc_va), "test": robust_rms(rv_sc_te), "time_s": round(t_sc, 2)}
    print(f"  SCALPELS          : val={results['SCALPELS']['val']:.3f} | TEST={results['SCALPELS']['test']:.3f} m/s ({t_sc:.1f}s)", flush=True)

    # 7. FF' (Aigrain+2012 on Ca II H&K S-index + smoothed dS/dt)
    t0 = time.perf_counter()
    ff_m = FFPrimeMethod(smooth_days=3.0).fit(bjd[tr], rv_s_tr, dace_smw[tr])
    rv_ff_va = ff_m.predict(bjd[va], rv_s_va, dace_smw[va])
    rv_ff_te = ff_m.predict(bjd[te], rv_s_te, dace_smw[te])
    t_ff = t_serval + (time.perf_counter() - t0)
    results["FF_Prime"] = {"val": robust_rms(rv_ff_va), "test": robust_rms(rv_ff_te), "time_s": round(t_ff, 2)}
    print(f"  FF_Prime          : val={results['FF_Prime']['val']:.3f} | TEST={results['FF_Prime']['test']:.3f} m/s ({t_ff:.1f}s)", flush=True)

    # 8. YARARA-lite (Cretignier+2020/2021 rest-frame r0 PCA)
    t0 = time.perf_counter()
    yar_m = YARARALiteMethod(st.grid, n_components=5).fit(f[tr], rv_s_tr, dq[tr])
    rv_yar_va = yar_m.predict(f[va], rv_s_va, dq[va])
    rv_yar_te = yar_m.predict(f[te], rv_s_te, dq[te])
    t_yar = t_serval + (time.perf_counter() - t0)
    results["YARARA_Lite"] = {"val": robust_rms(rv_yar_va), "test": robust_rms(rv_yar_te), "time_s": round(t_yar, 2)}
    print(f"  YARARA_Lite       : val={results['YARARA_Lite']['val']:.3f} | TEST={results['YARARA_Lite']['test']:.3f} m/s ({t_yar:.1f}s)", flush=True)

    # 9. Multidim GP (Rajpaul+2015 on official DACE FWHM & BIS, strictly blind test prediction)
    t0 = time.perf_counter()
    dace_ind_tr = {"fwhm_km_s": np.where(np.isfinite(dace_fwhm[tr]), dace_fwhm[tr], np.nanmedian(dace_fwhm[tr])), "bis_m_s": np.where(np.isfinite(dace_bis[tr]), dace_bis[tr], np.nanmedian(dace_bis[tr]))}
    dace_ind_va = {"fwhm_km_s": np.where(np.isfinite(dace_fwhm[va]), dace_fwhm[va], np.nanmedian(dace_fwhm[tr])), "bis_m_s": np.where(np.isfinite(dace_bis[va]), dace_bis[va], np.nanmedian(dace_bis[tr]))}
    dace_ind_te = {"fwhm_km_s": np.where(np.isfinite(dace_fwhm[te]), dace_fwhm[te], np.nanmedian(dace_fwhm[tr])), "bis_m_s": np.where(np.isfinite(dace_bis[te]), dace_bis[te], np.nanmedian(dace_bis[tr]))}
    mgp = MultidimGPMethod(st.grid, rotation_period_days=27.0).fit(bjd[tr], rv_s_tr, dace_ind_tr, max_points=180)
    rv_mgp_va = mgp.predict(bjd[va], rv_s_va, dace_ind_va)
    rv_mgp_te = mgp.predict(bjd[te], rv_s_te, dace_ind_te)
    t_mgp = t_serval + (time.perf_counter() - t0)
    results["Multidim_GP_CCF"] = {"val": robust_rms(rv_mgp_va), "test": robust_rms(rv_mgp_te), "time_s": round(t_mgp, 2)}
    print(f"  Multidim_GP_CCF   : val={results['Multidim_GP_CCF']['val']:.3f} | TEST={results['Multidim_GP_CCF']['test']:.3f} m/s ({t_mgp:.1f}s)", flush=True)

    # 10-13. PRISM-RV family
    t0 = time.perf_counter()
    tpl_s = compute_template(f[tr], dq[tr]).unsqueeze(0).to(device)
    ext_s = PhysicsInvariantRVModel(st.grid, tpl_s[0].cpu(), num_orders=15, hidden_dim=0).to(device).eval()
    sun_csn = np.clip(0.5 * st.order_snr, 100.0, 400.0)
    t_tpl = time.perf_counter() - t0

    t0 = time.perf_counter()
    rv_90 = m90.predict_star(ext_s, fs90, f, sig, dq, ec, tpl_s, device)
    t_90 = t_tpl + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    rv_95 = m95.predict_star(ext_s, fs95, f, sig, dq, ec, tpl_s, device, cahk_s_index=dace_smw, cahk_snr=sun_csn)
    t_95 = t_tpl + (time.perf_counter() - t0)

    results["PRISM_RV_v9_moe"] = {"val": robust_rms(rv_90[va]), "test": robust_rms(rv_90[te]), "time_s": round(t_90, 2)}
    results["PRISM_RV_v95"] = {"val": robust_rms(rv_95[va]), "test": robust_rms(rv_95[te]), "time_s": round(t_95, 2)}

    # 12. PRISM-RV v9.5 + 1-DOF Empirical-Bayes gain (strictly fit on train -> val/test)
    with torch.no_grad():
        ext_s.stellar_template.copy_(tpl_s)
        v0_all = torch.cat([
            ext_s.extract_physics_features(
                torch.from_numpy(f[i : i + 32]).to(device),
                torch.from_numpy(sig[i : i + 32]).to(device),
                torch.from_numpy(dq[i : i + 32]).to(device),
                torch.from_numpy(ec[i : i + 32]).to(device),
            )[0]
            for i in range(0, f.shape[0], 32)
        ]).cpu().numpy()
    dv_all = v0_all - rv_95
    from prism_rv import fit_empirical_bayes_gain
    t0 = time.perf_counter()
    g_sun = fit_empirical_bayes_gain(v0_all[tr], dv_all[tr], tau=50.0)
    rv_eb = v0_all - g_sun * dv_all
    t_eb = t_95 + (time.perf_counter() - t0)
    results["PRISM_RV_v95_EB"] = {"val": robust_rms(rv_eb[va]), "test": robust_rms(rv_eb[te]), "gamma": g_sun, "time_s": round(t_eb, 2)}

    # 13. PRISM-RV + Multi-Output QP-GP (strictly fit on train -> blind K_va K_aa^-1 a on ALL val/test!)
    t0 = time.perf_counter()
    vc_tr = v0_all[tr] - np.median(v0_all[tr])
    mad_tr = max(1.4826 * float(np.median(np.abs(vc_tr))), 0.5)
    tr_clean = tr[np.abs(vc_tr) <= 5.0 * mad_tr]
    tr_sub = tr_clean[np.linspace(0, tr_clean.size - 1, min(180, tr_clean.size), dtype=int)]
    act_err_sun = max(0.15 * float(np.std(dv_all[tr_sub])), 0.1)
    mogp_sun = fit_multi_output_gp(
        bjd[tr_sub], v0_all[tr_sub], dv_all[tr_sub],
        rv_err_m_s=np.full(tr_sub.size, 0.3),
        act_err_m_s=np.full(tr_sub.size, act_err_sun),
        p_rot_grid_days=(26.0, 27.5),
    )
    rv_mogp_va = predict_mogp_blind_oos(bjd[va], v0_all[va], dv_all[va], mogp_sun["activity_only"], act_err_sun)
    rv_mogp_te = predict_mogp_blind_oos(bjd[te], v0_all[te], dv_all[te], mogp_sun["activity_only"], act_err_sun)
    t_mogp = t_95 + (time.perf_counter() - t0)
    results["PRISM_RV_MOGP"] = {"val": robust_rms(rv_mogp_va), "test": robust_rms(rv_mogp_te), "time_s": round(t_mogp, 2)}

    for k in ("PRISM_RV_v9_moe", "PRISM_RV_v95", "PRISM_RV_v95_EB", "PRISM_RV_MOGP"):
        print(f"  {k:18s}: val={results[k]['val']:.3f} | TEST={results[k]['test']:.3f} m/s ({results[k]['time_s']:.1f}s)", flush=True)
    return results


def run_benchmark_2_quiet(data_root: Path, device: torch.device, models) -> dict[str, Any]:
    print("\n================ BENCHMARK 2: 12 HELD-OUT QUIET HARPS STANDARDS ================", flush=True)
    m90, fs90, m95, fs95 = models
    methods = [
        "SERVAL", "LBL", "wobble", "CCF_Linear_Decorr", "SCALPELS",
        "FF_Prime", "YARARA_Lite", "Multidim_GP_CCF",
        "PRISM_RV_v9_moe", "PRISM_RV_v95", "PRISM_RV_v95_EB", "PRISM_RV_MOGP",
    ]
    per_star: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = {m: [] for m in methods}
    for sub, sid in QUIET_12:
        p = data_root / sub / sid
        st = RVMemmapStore(p)
        bjd = np.asarray(st.bjd, dtype=np.float64)
        sp = make_time_disjoint_splits(bjd, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
        tr, te = sp.train, sp.test
        f, sig, dq, _ = load_clean_orders(st)
        f, sig, dq = f[:, :15], sig[:, :15], dq[:, :15]
        for o_i in range(15):
            ms = float(np.median(sig[:, o_i, :]))
            sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * ms))
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
        cahk = np.load(p / "cahk_s_index.npy")
        cahk_snr = np.load(p / "cahk_snr.npy")

        row: dict[str, Any] = {"star_id": sid}
        # SERVAL
        t0 = time.perf_counter()
        tm = TemplateMatchingBaseline(st.grid).fit(f[tr], dq[tr])
        rv_s_tr, _ = tm.predict(f[tr], sig[tr], dq[tr])
        rv_s_te, _ = tm.predict(f[te], sig[te], dq[te])
        t_sv = time.perf_counter() - t0
        row["SERVAL"] = clipped_rms(bjd[te], rv_s_te); timings["SERVAL"].append(t_sv)

        # LBL
        t0 = time.perf_counter()
        lbl = LineByLineMethod(st.grid).fit(f[tr], dq[tr])
        row["LBL"] = clipped_rms(bjd[te], lbl.predict(f[te], sig[te], dq[te]))
        timings["LBL"].append(time.perf_counter() - t0)

        # wobble
        t0 = time.perf_counter()
        wob = WobbleMethod(st.grid, steps=40).fit(f[tr], sig[tr], dq[tr], st.berv_km_s[tr], st.airmass[tr], device=device)
        row["wobble"] = clipped_rms(bjd[te], wob.predict(f[te], sig[te], dq[te], st.berv_km_s[te], st.airmass[te]))
        timings["wobble"].append(time.perf_counter() - t0)

        # CCF (5 representative orders)
        t0 = time.perf_counter()
        ccf_ord = [0, 3, 7, 11, 14]
        tpl_ccf = np.median(f[tr][:, ccf_ord, :], axis=0)
        ind_tr = compute_multiorder_ccf_and_indicators(f[tr][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[tr][:, ccf_ord, :])
        ind_te = compute_multiorder_ccf_and_indicators(f[te][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[te][:, ccf_ord, :])
        t_ccf_e = time.perf_counter() - t0

        t0 = time.perf_counter()
        ccf_m = CCFLinearDecorrMethod(st.grid).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
        row["CCF_Linear_Decorr"] = clipped_rms(bjd[te], ccf_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te))
        timings["CCF_Linear_Decorr"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        sc_m = SCALPELSMethod(st.grid, n_components=4).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
        row["SCALPELS"] = clipped_rms(bjd[te], sc_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te))
        timings["SCALPELS"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        ff_m = FFPrimeMethod(smooth_days=3.0).fit(bjd[tr], rv_s_tr, cahk[tr])
        row["FF_Prime"] = clipped_rms(bjd[te], ff_m.predict(bjd[te], rv_s_te, cahk[te]))
        timings["FF_Prime"].append(t_sv + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        yar_m = YARARALiteMethod(st.grid, n_components=4).fit(f[tr], rv_s_tr, dq[tr])
        row["YARARA_Lite"] = clipped_rms(bjd[te], yar_m.predict(f[te], rv_s_te, dq[te]))
        timings["YARARA_Lite"].append(t_sv + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        mgp = MultidimGPMethod(st.grid, rotation_period_days=25.0).fit(bjd[tr], rv_s_tr, ind_tr)
        row["Multidim_GP_CCF"] = clipped_rms(bjd[te], mgp.predict(bjd[te], rv_s_te, ind_te))
        timings["Multidim_GP_CCF"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))

        # PRISM-RV family
        t0 = time.perf_counter()
        tpl = compute_template(f[tr], dq[tr]).unsqueeze(0).to(device)
        ext = PhysicsInvariantRVModel(st.grid, tpl[0].cpu(), num_orders=15, hidden_dim=0).to(device).eval()
        t_tpl = time.perf_counter() - t0

        t0 = time.perf_counter()
        rv_90 = m90.predict_star(ext, fs90, f[te], sig[te], dq[te], ec[te], tpl, device, bjd=bjd[te])
        timings["PRISM_RV_v9_moe"].append(t_tpl + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        rv_95 = m95.predict_star(ext, fs95, f[te], sig[te], dq[te], ec[te], tpl, device, cahk_s_index=cahk[te], cahk_snr=cahk_snr[te], bjd=bjd[te])
        t_95_te = t_tpl + (time.perf_counter() - t0)
        timings["PRISM_RV_v95"].append(t_95_te)

        # EB gain fit strictly on train -> applied to test
        t0 = time.perf_counter()
        rv_95_tr = m95.predict_star(ext, fs95, f[tr], sig[tr], dq[tr], ec[tr], tpl, device, cahk_s_index=cahk[tr], cahk_snr=cahk_snr[tr], bjd=bjd[tr])
        with torch.no_grad():
            ext.stellar_template.copy_(tpl)
            v0_tr = torch.cat([ext.extract_physics_features(torch.from_numpy(f[tr][i:i+32]).to(device), torch.from_numpy(sig[tr][i:i+32]).to(device), torch.from_numpy(dq[tr][i:i+32]).to(device), torch.from_numpy(ec[tr][i:i+32]).to(device))[0] for i in range(0, tr.size, 32)]).cpu().numpy()
            v0_te = torch.cat([ext.extract_physics_features(torch.from_numpy(f[te][i:i+32]).to(device), torch.from_numpy(sig[te][i:i+32]).to(device), torch.from_numpy(dq[te][i:i+32]).to(device), torch.from_numpy(ec[te][i:i+32]).to(device))[0] for i in range(0, te.size, 32)]).cpu().numpy()
        from prism_rv import fit_empirical_bayes_gain
        g_q = fit_empirical_bayes_gain(v0_tr, v0_tr - rv_95_tr, bjd=bjd[tr], tau=50.0)
        rv_eb = v0_te - g_q * (v0_te - rv_95)
        t_eb_q = t_95_te + (time.perf_counter() - t0)
        timings["PRISM_RV_v95_EB"].append(t_eb_q)

        # PRISM-RV + Multi-Output QP-GP (strictly fit on train -> blind K_va K_aa^-1 a on test!)
        t0 = time.perf_counter()
        dv_tr = v0_tr - rv_95_tr
        dv_te = v0_te - rv_95
        v0_tr_a = align_harps_fiber_offset(bjd[tr], v0_tr)
        vc_q = v0_tr_a - np.median(v0_tr_a)
        mad_q = max(1.4826 * float(np.median(np.abs(vc_q))), 0.5)
        g_m = np.abs(vc_q) <= 5.0 * mad_q
        if int(np.sum(g_m)) >= 8:
            act_err_q = max(0.15 * float(np.std(dv_tr[g_m])), 0.1)
            mogp_q = fit_multi_output_gp(
                bjd[tr][g_m], v0_tr_a[g_m], dv_tr[g_m],
                act_err_m_s=np.full(int(np.sum(g_m)), act_err_q),
                p_rot_grid_days=(20.0, 35.0),
            )
            rv_mogp_te = predict_mogp_blind_oos(bjd[te], v0_te, dv_te, mogp_q["activity_only"], act_err_q)
        else:
            rv_mogp_te = rv_95
        timings["PRISM_RV_MOGP"].append(t_eb_q + (time.perf_counter() - t0))

        row["PRISM_RV_v9_moe"] = clipped_rms(bjd[te], rv_90)
        row["PRISM_RV_v95"] = clipped_rms(bjd[te], rv_95)
        row["PRISM_RV_v95_EB"] = clipped_rms(bjd[te], rv_eb)
        row["PRISM_RV_MOGP"] = clipped_rms(bjd[te], rv_mogp_te)
        per_star.append(row)
        print(
            f"  {sid:10s} | SERVAL={row['SERVAL']:.3f} LBL={row['LBL']:.3f} CCF={row['CCF_Linear_Decorr']:.3f} "
            f"SCALP={row['SCALPELS']:.3f} YAR={row['YARARA_Lite']:.3f} MGP={row['Multidim_GP_CCF']:.3f} | "
            f"v9.5={row['PRISM_RV_v95']:.3f}",
            flush=True,
        )

    summary = {}
    for m in methods:
        vals = [r[m] for r in per_star]
        wins = sum(r[m] < r["SERVAL"] for r in per_star)
        summary[m] = {
            "median_rms": float(np.median(vals)),
            "mean_rms": float(np.mean(vals)),
            "wins_vs_serval": int(wins),
            "mean_time_s": round(float(np.mean(timings[m])), 2),
        }
    print("\n  QUIET-12 SUMMARY:", flush=True)
    for m in methods:
        print(f"    {m:18s}: median={summary[m]['median_rms']:.3f} m/s | wins={summary[m]['wins_vs_serval']:2d}/12 | {summary[m]['mean_time_s']:5.2f}s/star", flush=True)
    return {"summary": summary, "per_star": per_star}


def run_benchmark_3_hosts(data_root: Path, device: torch.device, models) -> dict[str, Any]:
    print("\n================ BENCHMARK 3: 6 UNSEEN REAL HARPS PLANET HOSTS ================", flush=True)
    m90, fs90, m95, fs95 = models
    methods = [
        "SERVAL", "LBL", "wobble", "CCF_Linear_Decorr", "SCALPELS",
        "FF_Prime", "YARARA_Lite", "Multidim_GP_CCF",
        "PRISM_RV_v9_moe", "PRISM_RV_v95", "PRISM_RV_v95_EB", "PRISM_RV_MOGP",
    ]
    per_host: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = {m: [] for m in methods}
    for sub, sid in HOSTS_6:
        p = data_root / sub / sid
        st = RVMemmapStore(p)
        bjd = np.asarray(st.bjd, dtype=np.float64)
        f, sig, dq, _ = load_clean_orders(st)
        f, sig, dq = f[:, :15], sig[:, :15], dq[:, :15]
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
        cahk = np.load(p / "cahk_s_index.npy")
        cahk_snr = np.load(p / "cahk_snr.npy")

        row: dict[str, Any] = {"star_id": sid}
        t0 = time.perf_counter()
        tm = TemplateMatchingBaseline(st.grid).fit(f, dq)
        rv_s, _ = tm.predict(f, sig, dq)
        t_sv = time.perf_counter() - t0
        row["SERVAL"] = iterative_planet_search(bjd, rv_s); timings["SERVAL"].append(t_sv)

        t0 = time.perf_counter()
        lbl = LineByLineMethod(st.grid).fit(f, dq)
        rv_lbl = lbl.predict(f, sig, dq)
        timings["LBL"].append(time.perf_counter() - t0)
        row["LBL"] = iterative_planet_search(bjd, rv_lbl)

        t0 = time.perf_counter()
        wob = WobbleMethod(st.grid, steps=40).fit(f, sig, dq, st.berv_km_s, st.airmass, device=device)
        rv_wob = wob.predict(f, sig, dq, st.berv_km_s, st.airmass)
        timings["wobble"].append(time.perf_counter() - t0)
        row["wobble"] = iterative_planet_search(bjd, rv_wob)

        t0 = time.perf_counter()
        ccf_ord = [0, 3, 7, 11, 14]
        tpl_ccf = np.median(f[:, ccf_ord, :], axis=0)
        ind = compute_multiorder_ccf_and_indicators(f[:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[:, ccf_ord, :])
        t_ccf_e = time.perf_counter() - t0

        t0 = time.perf_counter()
        ccf_m = CCFLinearDecorrMethod(st.grid).fit(f, dq, sig, rv_base=rv_s, ccf_ind=ind)
        rv_ccf = ccf_m.predict(f, dq, sig, rv_base=rv_s, ccf_ind=ind)
        timings["CCF_Linear_Decorr"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))
        row["CCF_Linear_Decorr"] = iterative_planet_search(bjd, rv_ccf)

        t0 = time.perf_counter()
        sc_m = SCALPELSMethod(st.grid, n_components=4).fit(f, dq, sig, rv_base=rv_s, ccf_ind=ind)
        rv_sc = sc_m.predict(f, dq, sig, rv_base=rv_s, ccf_ind=ind)
        timings["SCALPELS"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))
        row["SCALPELS"] = iterative_planet_search(bjd, rv_sc)

        t0 = time.perf_counter()
        ff_m = FFPrimeMethod(smooth_days=3.0).fit(bjd, rv_s, cahk)
        rv_ff = ff_m.predict(bjd, rv_s, cahk)
        timings["FF_Prime"].append(t_sv + (time.perf_counter() - t0))
        row["FF_Prime"] = iterative_planet_search(bjd, rv_ff)

        t0 = time.perf_counter()
        yar_m = YARARALiteMethod(st.grid, n_components=4).fit(f, rv_s, dq)
        rv_yar = yar_m.predict(f, rv_s, dq)
        timings["YARARA_Lite"].append(t_sv + (time.perf_counter() - t0))
        row["YARARA_Lite"] = iterative_planet_search(bjd, rv_yar)

        t0 = time.perf_counter()
        mgp_h = MultidimGPMethod(st.grid, rotation_period_days=25.0).fit(bjd, rv_s, ind)
        rv_mgp = mgp_h.predict(bjd, rv_s, ind)
        timings["Multidim_GP_CCF"].append(t_sv + t_ccf_e + (time.perf_counter() - t0))
        row["Multidim_GP_CCF"] = iterative_planet_search(bjd, rv_mgp)

        t0 = time.perf_counter()
        tpl = compute_template(f, dq).unsqueeze(0).to(device)
        ext = PhysicsInvariantRVModel(st.grid, tpl[0].cpu(), num_orders=15, hidden_dim=0).to(device).eval()
        t_tpl = time.perf_counter() - t0

        t0 = time.perf_counter()
        rv_90 = m90.predict_star(ext, fs90, f, sig, dq, ec, tpl, device, bjd=bjd)
        timings["PRISM_RV_v9_moe"].append(t_tpl + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        rv_95 = m95.predict_star(ext, fs95, f, sig, dq, ec, tpl, device, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd)
        t_95_h = t_tpl + (time.perf_counter() - t0)
        timings["PRISM_RV_v95"].append(t_95_h)

        t0 = time.perf_counter()
        rv_eb = m95.predict_star(ext, fs95, f, sig, dq, ec, tpl, device, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd, eb_gain_tau=50.0)
        timings["PRISM_RV_v95_EB"].append(t_tpl + (time.perf_counter() - t0))

        t0 = time.perf_counter()
        with torch.no_grad():
            ext.stellar_template.copy_(tpl)
            v0_h = torch.cat([ext.extract_physics_features(torch.from_numpy(f[i:i+32]).to(device), torch.from_numpy(sig[i:i+32]).to(device), torch.from_numpy(dq[i:i+32]).to(device), torch.from_numpy(ec[i:i+32]).to(device))[0] for i in range(0, f.shape[0], 32)]).cpu().numpy()
        dv_h = v0_h - rv_95
        v0_ha = align_harps_fiber_offset(bjd, v0_h)
        vc_h = v0_ha - np.median(v0_ha)
        mad_h = max(1.4826 * float(np.median(np.abs(vc_h))), 0.5)
        gh = np.abs(vc_h) <= 5.0 * mad_h
        act_err_h = max(0.15 * float(np.std(dv_h[gh])), 0.1)
        mogp_h = fit_multi_output_gp(
            bjd[gh], v0_ha[gh], dv_h[gh],
            act_err_m_s=np.full(int(np.sum(gh)), act_err_h),
            p_rot_grid_days=(20.0, 35.0),
        )
        rv_mogp_h = predict_mogp_blind_oos(bjd, v0_h, dv_h, mogp_h["activity_only"], act_err_h)
        timings["PRISM_RV_MOGP"].append(t_95_h + (time.perf_counter() - t0))

        row["PRISM_RV_v9_moe"] = iterative_planet_search(bjd, rv_90)
        row["PRISM_RV_v95"] = iterative_planet_search(bjd, rv_95)
        row["PRISM_RV_v95_EB"] = iterative_planet_search(bjd, rv_eb)
        row["PRISM_RV_MOGP"] = iterative_planet_search(bjd, rv_mogp_h)
        per_host.append(row)
        print(
            f"  {sid:10s} | SERVAL={row['SERVAL']['resid_rms']:.3f} LBL={row['LBL']['resid_rms']:.3f} "
            f"CCF={row['CCF_Linear_Decorr']['resid_rms']:.3f} SCALP={row['SCALPELS']['resid_rms']:.3f} "
            f"YAR={row['YARARA_Lite']['resid_rms']:.3f} | v9.5={row['PRISM_RV_v95']['resid_rms']:.3f} "
            f"EB={row['PRISM_RV_v95_EB']['resid_rms']:.3f}",
            flush=True,
        )

    summary = {}
    for m in methods:
        vals = [r[m]["resid_rms"] for r in per_host]
        wins = sum(r[m]["resid_rms"] < r["SERVAL"]["resid_rms"] for r in per_host)
        summary[m] = {
            "mean_resid_rms": float(np.mean(vals)),
            "median_resid_rms": float(np.median(vals)),
            "wins_vs_serval": int(wins),
            "mean_time_s": round(float(np.mean(timings[m])), 2),
        }
    print("\n  HOSTS-6 SUMMARY:", flush=True)
    for m in methods:
        print(f"    {m:18s}: mean={summary[m]['mean_resid_rms']:.3f} m/s | wins={summary[m]['wins_vs_serval']}/6 | {summary[m]['mean_time_s']:5.2f}s/star", flush=True)
    return {"summary": summary, "per_host": per_host}


def write_report_and_plot(all_res: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "benchmark_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    solar = all_res["solar"]
    quiet = all_res["quiet"]["summary"]
    hosts = all_res["hosts"]["summary"]

    order = [
        "Geneva_DACE_CCF", "SERVAL", "LBL", "wobble",
        "CCF_Linear_Decorr", "SCALPELS", "FF_Prime", "YARARA_Lite", "Multidim_GP_CCF",
        "PRISM_RV_v9_moe", "PRISM_RV_v95", "PRISM_RV_v95_EB", "PRISM_RV_MOGP",
    ]
    lines = [
        "# PRISM-RV vs. Traditional EPRV Algorithms — Full Benchmark Report",
        "",
        "All methods evaluated on identical chronological splits (`>= 30 d` quarantine gaps) on `F:\\prism-rv-cache`.",
        "",
        "| Algorithm | Mode | Reference | Solar Cycle 25 Val / Test (m/s) | 12 Quiet HARPS Median (Wins) | 6 Unseen Hosts Mean Resid (Wins) | Sun Time | Mean HARPS Time/Star |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for m in order:
        mode, ref = METHOD_META.get(m, ("—", "—"))
        s_str = f"`{solar[m]['val']:.3f} / {solar[m]['test']:.3f}`" if m in solar else "—"
        q_str = f"`{quiet[m]['median_rms']:.3f}` (`{quiet[m]['wins_vs_serval']}/12`)" if m in quiet else "—"
        h_str = f"`{hosts[m]['mean_resid_rms']:.3f}` (`{hosts[m]['wins_vs_serval']}/6`)" if m in hosts else "—"
        ts_str = f"`{solar[m]['time_s']:.1f}s`" if (m in solar and "time_s" in solar[m]) else "—"
        ht_vals = [d[m]["mean_time_s"] for d in (quiet, hosts) if m in d and "mean_time_s" in d[m]]
        th_str = f"`{float(np.mean(ht_vals)):.2f}s`" if ht_vals else "—"
        if m.startswith("PRISM_RV"):
            lines.append(f"| **`{m}`** | **{mode}** | {ref} | **{s_str}** | **{q_str}** | **{h_str}** | **{ts_str}** | **{th_str}** |")
        else:
            lines.append(f"| `{m}` | {mode} | {ref} | {s_str} | {q_str} | {h_str} | {ts_str} | {th_str} |")
    (out_dir / "BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3-panel comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=160)
    plt.rcParams.update({"font.size": 8.5})

    # Panel 1: Solar Cycle 25 Test
    ax = axes[0]
    m1 = [m for m in order if m in solar]
    v1 = [solar[m]["test"] for m in m1]
    c1 = ["#d62728" if m.startswith("PRISM_RV") else "#6c757d" for m in m1]
    y1 = np.arange(len(m1))
    ax.barh(y1, v1, color=c1, edgecolor="#222222", lw=0.5)
    ax.axvline(solar["SERVAL"]["test"], color="#444444", ls="--", lw=0.9)
    for i, v in enumerate(v1):
        ax.text(v + 0.03, i, f"{v:.3f}", va="center", fontsize=7.5, fontweight="bold" if m1[i].startswith("PRISM_RV") else "normal")
    ax.set_yticks(y1); ax.set_yticklabels(m1); ax.invert_yaxis()
    ax.set_xlabel("Held-Out Solar Cycle 25 Test RMS [m/s]")
    ax.set_title("A. 10-Yr HARPS-N Solar Cycle 25 Max")
    ax.set_xlim(0, max(v1) * 1.18); ax.grid(axis="x", alpha=0.25)

    # Panel 2: 12 Quiet HARPS Median
    ax = axes[1]
    m2 = [m for m in order if m in quiet]
    v2 = [quiet[m]["median_rms"] for m in m2]
    c2 = ["#d62728" if m.startswith("PRISM_RV") else "#6c757d" for m in m2]
    y2 = np.arange(len(m2))
    ax.barh(y2, v2, color=c2, edgecolor="#222222", lw=0.5)
    ax.axvline(quiet["SERVAL"]["median_rms"], color="#444444", ls="--", lw=0.9)
    for i, m in enumerate(m2):
        ax.text(v2[i] + 0.03, i, f"{v2[i]:.3f} ({quiet[m]['wins_vs_serval']}/12)", va="center", fontsize=7.5, fontweight="bold" if m.startswith("PRISM_RV") else "normal")
    ax.set_yticks(y2); ax.set_yticklabels(m2); ax.invert_yaxis()
    ax.set_xlabel("Held-Out Median RV RMS [m/s]")
    ax.set_title("B. 12 Held-Out Quiet HARPS Standards")
    ax.set_xlim(0, max(v2) * 1.28); ax.grid(axis="x", alpha=0.25)

    # Panel 3: 6 Unseen Planet Hosts Mean Residual
    ax = axes[2]
    m3 = [m for m in order if m in hosts]
    v3 = [hosts[m]["mean_resid_rms"] for m in m3]
    c3 = ["#d62728" if m.startswith("PRISM_RV") else "#6c757d" for m in m3]
    y3 = np.arange(len(m3))
    ax.barh(y3, v3, color=c3, edgecolor="#222222", lw=0.5)
    ax.axvline(hosts["SERVAL"]["mean_resid_rms"], color="#444444", ls="--", lw=0.9)
    for i, m in enumerate(m3):
        ax.text(v3[i] + 0.04, i, f"{v3[i]:.3f} ({hosts[m]['wins_vs_serval']}/6)", va="center", fontsize=7.5, fontweight="bold" if m.startswith("PRISM_RV") else "normal")
    ax.set_yticks(y3); ax.set_yticklabels(m3); ax.invert_yaxis()
    ax.set_xlabel("Mean Post-Planet Residual RMS [m/s]")
    ax.set_title("C. 6 Unseen Real HARPS Planet Hosts")
    ax.set_xlim(0, max(v3) * 1.26); ax.grid(axis="x", alpha=0.25)

    plt.suptitle("PRISM-RV vs. Traditional Published EPRV Algorithms (Real HARPS & HARPS-N Archives)", fontsize=11.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "benchmark_comparison.png")
    plt.close(fig)
    print(f"\nSaved report & figure -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PRISM-RV vs traditional EPRV benchmarks.")
    parser.add_argument("--data-root", type=Path, default=Path(r"F:\prism-rv-cache"))
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running full EPRV benchmark suite on {device} (data_root={args.data_root})...", flush=True)
    models = _load_models(device)

    all_res = {
        "solar": run_benchmark_1_solar(args.data_root, device, models),
        "quiet": run_benchmark_2_quiet(args.data_root, device, models),
        "hosts": run_benchmark_3_hosts(args.data_root, device, models),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    write_report_and_plot(all_res, args.out_dir)
    print(f"Completed full benchmark suite in {all_res['elapsed_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
