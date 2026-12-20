"""Stage 2 temporal vetting: Quasi-Periodic Rotation GP, split-half coherence, and chromaticity.

Complements single-epoch ``PRISM-RV`` activity mitigation by modeling the 90-degree
phase-shifted rotational starspot term (proportional to dI/dt) via an exact
Quasi-Periodic Gaussian Process and comparing 4 nested/competing models by BIC:
  1. Null (constant + white jitter)
  2. Circular Keplerian + white jitter
  3. Pure Quasi-Periodic Rotation GP + white jitter
  4. Joint Quasi-Periodic Rotation GP + Circular Keplerian + white jitter
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def nightly_bin_rv(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    rv_err_m_s: np.ndarray | None = None,
    *,
    bin_days: float = 0.3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median-bin exposures separated by less than ``bin_days`` into independent nights."""
    order = np.argsort(bjd)
    t = np.asarray(bjd, dtype=np.float64)[order]
    y = np.asarray(rv_m_s, dtype=np.float64)[order]
    e = np.asarray(rv_err_m_s, dtype=np.float64)[order] if rv_err_m_s is not None else np.full_like(y, 0.5)

    out_t, out_y, out_e = [], [], []
    i = 0
    n = t.size
    while i < n:
        j = i + 1
        while j < n and (t[j] - t[i]) < bin_days:
            j += 1
        out_t.append(float(np.median(t[i:j])))
        out_y.append(float(np.median(y[i:j])))
        out_e.append(float(np.median(e[i:j]) / np.sqrt(j - i)))
        i = j
    return np.asarray(out_t, dtype=np.float64), np.asarray(out_y, dtype=np.float64), np.asarray(out_e, dtype=np.float64)


def qp_gp_kernel(
    dt: np.ndarray,
    amp: float,
    lengthscale: float,
    p_rot: float,
    gamma: float,
) -> np.ndarray:
    """Standard Quasi-Periodic stellar-rotation covariance kernel."""
    return (amp ** 2) * np.exp(
        -0.5 * (dt / max(lengthscale, 1.0)) ** 2
        - float(gamma) * np.sin(np.pi * dt / max(p_rot, 1.0)) ** 2
    )


def _gp_log_marginal_likelihood(
    t: np.ndarray,
    resid: np.ndarray,
    err: np.ndarray,
    amp: float,
    lengthscale: float,
    p_rot: float,
    gamma: float,
    jitter: float,
) -> float:
    dt = t[:, None] - t[None, :]
    cov = qp_gp_kernel(dt, amp, lengthscale, p_rot, gamma)
    cov[np.diag_indices_from(cov)] += err ** 2 + jitter ** 2 + 1e-8
    try:
        c_fac = cho_factor(cov, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return -1e12
    alpha = cho_solve(c_fac, resid, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
    return -0.5 * (float(resid @ alpha) + logdet + t.size * np.log(2.0 * np.pi))


def _white_log_likelihood(resid: np.ndarray, err: np.ndarray, jitter: float) -> float:
    var = err ** 2 + jitter ** 2 + 1e-8
    return -0.5 * float(np.sum(resid ** 2 / var + np.log(2.0 * np.pi * var)))


def _fit_sinusoid_phase(t: np.ndarray, y: np.ndarray, period_days: float) -> tuple[float, float, float]:
    """Return ``(K_m_s, phase_rad, offset_m_s)`` for fixed ``period_days``."""
    phi = 2.0 * np.pi * t / float(period_days)
    design = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    k_amp = float(np.hypot(coef[1], coef[2]))
    phase = float(np.arctan2(-coef[2], coef[1]))
    return k_amp, phase, float(coef[0])


def _angle_diff_deg(phi1: float, phi2: float) -> float:
    d = (phi1 - phi2 + np.pi) % (2.0 * np.pi) - np.pi
    return float(abs(np.rad2deg(d)))


def split_half_phase_coherence(bjd: np.ndarray, rv_m_s: np.ndarray, period_days: float) -> dict[str, float]:
    """Check amplitude and phase coherence between chronological first and second halves."""
    order = np.argsort(bjd)
    t = np.asarray(bjd, dtype=np.float64)[order]
    y = np.asarray(rv_m_s, dtype=np.float64)[order]
    t0 = float(t[0])
    mid = t.size // 2
    k1, p1, _ = _fit_sinusoid_phase(t[:mid] - t0, y[:mid], period_days)
    k2, p2, _ = _fit_sinusoid_phase(t[mid:] - t0, y[mid:], period_days)
    return {
        "k_first_half_m_s": k1,
        "k_second_half_m_s": k2,
        "delta_phase_deg": _angle_diff_deg(p1, p2),
        "n_first_half": int(mid),
        "n_second_half": int(t.size - mid),
    }


def chromatic_consistency(
    bjd: np.ndarray,
    rv_blue_m_s: np.ndarray,
    rv_red_m_s: np.ndarray,
    period_days: float,
) -> dict[str, float]:
    """Compare blue-order vs. red-order amplitude and phase at ``period_days``."""
    t = np.asarray(bjd, dtype=np.float64) - float(np.min(bjd))
    kb, pb, _ = _fit_sinusoid_phase(t, np.asarray(rv_blue_m_s, dtype=np.float64), period_days)
    kr, pr, _ = _fit_sinusoid_phase(t, np.asarray(rv_red_m_s, dtype=np.float64), period_days)
    return {
        "k_blue_m_s": kb,
        "k_red_m_s": kr,
        "k_ratio_blue_over_red": float(kb / max(kr, 1e-6)),
        "delta_phase_deg": _angle_diff_deg(pb, pr),
    }


def fit_stage2_models(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    rv_err_m_s: np.ndarray | None,
    candidate_period_days: float,
    *,
    p_rot_grid_days: tuple[float, ...] = (15.0, 25.0, 35.0, 50.0, 75.0),
) -> dict[str, Any]:
    """Fit Null, Circular Keplerian, Pure QP-GP, and Joint QP-GP+Planet and compare by BIC."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    t_rel = t - float(t[0])
    y = np.asarray(rv_m_s, dtype=np.float64).reshape(-1)
    err = np.asarray(rv_err_m_s, dtype=np.float64).reshape(-1) if rv_err_m_s is not None else np.full_like(y, 0.5)
    n = int(t.size)
    y_std = max(float(np.std(y)), 0.5)

    def _bic(logl: float, k: int) -> float:
        return float(k * np.log(max(n, 2)) - 2.0 * logl)

    # 1. Null model: c0 + white jitter (k = 2)
    res_null = minimize(
        lambda p: -_white_log_likelihood(y - p[0], err, np.exp(p[1])),
        x0=[float(np.mean(y)), np.log(y_std)],
        method="Nelder-Mead",
    )
    ll_null = -float(res_null.fun)
    bic_null = _bic(ll_null, 2)

    # 2. Circular Keplerian: c0 + A cos(wt) + B sin(wt) + P + white jitter (k = 5)
    p0 = float(candidate_period_days)
    p_lo, p_hi = max(1.5, 0.92 * p0), 1.08 * p0

    def _kep_nll(params: np.ndarray) -> float:
        per, log_jit = float(params[0]), float(params[1])
        if not (p_lo <= per <= p_hi) or not (-4.0 <= log_jit <= 4.0):
            return 1e12
        jit = float(np.exp(log_jit))
        w = 1.0 / np.sqrt(err ** 2 + jit ** 2 + 1e-8)
        phi = 2.0 * np.pi * t_rel / per
        des = np.column_stack([np.ones_like(phi), np.cos(phi), np.sin(phi)])
        coef, *_ = np.linalg.lstsq(des * w[:, None], y * w, rcond=None)
        return -_white_log_likelihood(y - des @ coef, err, jit)

    res_kep = minimize(_kep_nll, x0=[p0, np.log(max(0.5 * y_std, 0.3))], method="Nelder-Mead")
    p_fit = float(res_kep.x[0])
    jit_kep = float(np.exp(res_kep.x[1]))
    w_k = 1.0 / np.sqrt(err ** 2 + jit_kep ** 2 + 1e-8)
    phi_k = 2.0 * np.pi * t_rel / p_fit
    des_k = np.column_stack([np.ones_like(phi_k), np.cos(phi_k), np.sin(phi_k)])
    coef_k, *_ = np.linalg.lstsq(des_k * w_k[:, None], y * w_k, rcond=None)
    k_fit = float(np.hypot(coef_k[1], coef_k[2]))
    ll_kep = -float(res_kep.fun)
    bic_kep = _bic(ll_kep, 5)

    # 3. Pure Quasi-Periodic Rotation GP: c0 + (amp, lambda, P_rot, gamma, jitter) (k = 6)
    best_gp = (-1e12, None)
    for pr_init in p_rot_grid_days:
        def _gp_nll(params: np.ndarray) -> float:
            c0, log_a, log_lam, log_pr, log_g, log_j = params
            if not (-3.0 <= log_a <= 4.0 and np.log(5.0) <= log_lam <= np.log(800.0)):
                return 1e12
            if not (np.log(5.0) <= log_pr <= np.log(150.0) and np.log(0.1) <= log_g <= np.log(20.0)):
                return 1e12
            if not (-4.0 <= log_j <= 4.0):
                return 1e12
            return -_gp_log_marginal_likelihood(
                t_rel, y - c0, err, np.exp(log_a), np.exp(log_lam), np.exp(log_pr), np.exp(log_g), np.exp(log_j)
            )

        r = minimize(
            _gp_nll,
            x0=[float(np.mean(y)), np.log(y_std), np.log(max(2.0 * pr_init, 30.0)), np.log(pr_init), np.log(2.0), np.log(0.5)],
            method="Nelder-Mead",
            options={"maxiter": 800},
        )
        if -float(r.fun) > best_gp[0]:
            best_gp = (-float(r.fun), r.x.copy())

    ll_gp, x_gp = best_gp
    assert x_gp is not None
    bic_gp = _bic(ll_gp, 6)

    # 4. Joint QP-GP + Circular Keplerian (k = 9)
    def _joint_nll(params: np.ndarray) -> float:
        c0, a_c, b_s, per, log_a, log_lam, log_pr, log_g, log_j = params
        if not (p_lo <= per <= p_hi):
            return 1e12
        if not (-3.0 <= log_a <= 4.0 and np.log(5.0) <= log_lam <= np.log(800.0)):
            return 1e12
        if not (np.log(5.0) <= log_pr <= np.log(150.0) and np.log(0.1) <= log_g <= np.log(20.0)):
            return 1e12
        if not (-4.0 <= log_j <= 4.0):
            return 1e12
        phi = 2.0 * np.pi * t_rel / per
        model_pl = c0 + a_c * np.cos(phi) + b_s * np.sin(phi)
        return -_gp_log_marginal_likelihood(
            t_rel, y - model_pl, err, np.exp(log_a), np.exp(log_lam), np.exp(log_pr), np.exp(log_g), np.exp(log_j)
        )

    res_joint = minimize(
        _joint_nll,
        x0=[
            float(coef_k[0]), float(coef_k[1]), float(coef_k[2]), p_fit,
            float(np.log(max(0.5 * y_std, 0.3))), float(x_gp[2]), float(x_gp[3]), float(x_gp[4]), float(np.log(max(jit_kep, 0.3))),
        ],
        method="Nelder-Mead",
        options={"maxiter": 1200},
    )
    ll_joint = -float(res_joint.fun)
    bic_joint = _bic(ll_joint, 9)
    k_joint = float(np.hypot(res_joint.x[1], res_joint.x[2]))

    return {
        "n_epochs": n,
        "null": {"logL": ll_null, "bic": bic_null, "jitter_m_s": float(np.exp(res_null.x[1]))},
        "keplerian_circular": {
            "logL": ll_kep,
            "bic": bic_kep,
            "period_days": p_fit,
            "k_m_s": k_fit,
            "jitter_m_s": jit_kep,
            "delta_bic_vs_null": bic_kep - bic_null,
        },
        "qp_gp": {
            "logL": ll_gp,
            "bic": bic_gp,
            "amp_m_s": float(np.exp(x_gp[1])),
            "lengthscale_days": float(np.exp(x_gp[2])),
            "p_rot_days": float(np.exp(x_gp[3])),
            "gamma": float(np.exp(x_gp[4])),
            "jitter_m_s": float(np.exp(x_gp[5])),
            "delta_bic_vs_null": bic_gp - bic_null,
        },
        "qp_gp_plus_planet": {
            "logL": ll_joint,
            "bic": bic_joint,
            "period_days": float(res_joint.x[3]),
            "k_m_s": k_joint,
            "amp_m_s": float(np.exp(res_joint.x[4])),
            "p_rot_days": float(np.exp(res_joint.x[6])),
            "jitter_m_s": float(np.exp(res_joint.x[8])),
            "delta_bic_vs_gp": bic_joint - bic_gp,
        },
        "delta_bic_keplerian_vs_gp": bic_kep - bic_gp,
    }


def qp_gp_kernel_and_derivatives(
    dt: np.ndarray,
    lengthscale: float,
    p_rot: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact unit-amplitude Quasi-Periodic kernel and its time derivatives ``(k00, k01, k10, k11)``.

    For ``r = t_i - t_j``:
      - ``k00 = Cov(G(t_i), G(t_j)) = k(r)``
      - ``k01 = Cov(G(t_i), dG/dt(t_j)) = -dk/dr``
      - ``k10 = Cov(dG/dt(t_i), G(t_j)) = +dk/dr = -k01``
      - ``k11 = Cov(dG/dt(t_i), dG/dt(t_j)) = -d^2k/dr^2``
    """
    lam = max(float(lengthscale), 1.0)
    pr = max(float(p_rot), 1.0)
    gam = max(float(gamma), 1e-4)
    inv_l2 = 1.0 / (lam * lam)
    w = np.pi / pr

    k00 = np.exp(-0.5 * (dt * dt) * inv_l2 - gam * np.sin(w * dt) ** 2)
    g = -dt * inv_l2 - gam * w * np.sin(2.0 * w * dt)
    gp = -inv_l2 - 2.0 * gam * (w * w) * np.cos(2.0 * w * dt)

    k10 = k00 * g
    k01 = -k10
    k11 = -k00 * (g * g + gp)
    return k00, k01, k10, k11


def _mogp_profile_eval(
    t_rel: np.ndarray,
    dt: np.ndarray,
    y_joint: np.ndarray,
    err_v: np.ndarray,
    err_a: np.ndarray,
    H: np.ndarray,
    params: np.ndarray,
) -> tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact profile log-likelihood and GLS mean coefficients for the 2-output QP-GP."""
    v_c, v_r, log_lc, log_lam, log_pr, log_gam, log_jv, log_ja = [float(x) for x in params]
    if not (
        -50.0 <= v_c <= 50.0
        and -150.0 <= v_r <= 150.0
        and -5.0 <= log_lc <= 5.0
        and np.log(4.0) <= log_lam <= np.log(800.0)
        and np.log(3.0) <= log_pr <= np.log(200.0)
        and -3.0 <= log_gam <= 3.0
        and -4.0 <= log_jv <= 4.0
        and -4.0 <= log_ja <= 4.0
    ):
        return -1e12, None, None, None

    l_c = float(np.exp(log_lc))
    lam = float(np.exp(log_lam))
    pr = float(np.exp(log_pr))
    gam = float(np.exp(log_gam))
    jv = float(np.exp(log_jv))
    ja = float(np.exp(log_ja))

    n = t_rel.size
    k00, k01, k10, k11 = qp_gp_kernel_and_derivatives(dt, lam, pr, gam)
    # Note: for stationary kernels k01 + k10 == 0 identically on K_vv!
    K_vv_sig = (v_c * v_c) * k00 + (v_r * v_r) * k11
    K_va = (v_c * l_c) * k00 + (v_r * l_c) * k10
    K_aa_sig = (l_c * l_c) * k00

    K = np.empty((2 * n, 2 * n), dtype=np.float64)
    K[:n, :n] = K_vv_sig
    K[:n, n:] = K_va
    K[n:, :n] = K_va.T
    K[n:, n:] = K_aa_sig
    K[np.arange(n), np.arange(n)] += err_v * err_v + jv * jv + 1e-6
    K[np.arange(n, 2 * n), np.arange(n, 2 * n)] += err_a * err_a + ja * ja + 1e-6

    try:
        c_fac = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return -1e12, None, None, None

    # Exact GLS profiling over linear mean parameters H (offsets + optional Keplerian [A, B])
    Kinv_H = cho_solve(c_fac, H, check_finite=False)
    Kinv_y = cho_solve(c_fac, y_joint, check_finite=False)
    Ht_Kinv_H = H.T @ Kinv_H
    Ht_Kinv_H[np.diag_indices_from(Ht_Kinv_H)] += 1e-9
    try:
        beta = np.linalg.solve(Ht_Kinv_H, H.T @ Kinv_y)
    except np.linalg.LinAlgError:
        return -1e12, None, None, None

    resid = y_joint - H @ beta
    alpha = cho_solve(c_fac, resid, check_finite=False)
    logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
    ll = -0.5 * (float(resid @ alpha) + logdet + (2 * n) * np.log(2.0 * np.pi))
    if not np.isfinite(ll):
        return -1e12, None, None, None

    # Exact posterior conditional mean of stellar activity RV: E[V_c G + V_r dG/dt | v0, a]
    K_act_obs = np.concatenate([K_vv_sig, K_va], axis=1)  # [N, 2N]
    rv_act_post = K_act_obs @ alpha
    # Strictly planet-blind conditional mean given ONLY the activity proxy a(t): K_va K_aa^{-1} r_a
    K_aa = K[n:, n:]
    try:
        c_aa = cho_factor(K_aa, lower=True, check_finite=False)
        rv_act_blind = K_va @ cho_solve(c_aa, resid[n:], check_finite=False)
    except np.linalg.LinAlgError:
        rv_act_blind = np.zeros(n, dtype=np.float64)
    return ll, beta, rv_act_post, rv_act_blind


def fit_multi_output_gp(
    bjd: np.ndarray,
    v0_m_s: np.ndarray,
    dv_act_m_s: np.ndarray,
    *,
    rv_err_m_s: np.ndarray | None = None,
    act_err_m_s: np.ndarray | None = None,
    instrument_labels: np.ndarray | None = None,
    candidate_period_days: float | None = None,
    p_rot_grid_days: tuple[float, ...] = (15.0, 25.0, 40.0),
) -> dict[str, Any]:
    """Option 3: Joint 2-output Quasi-Periodic GP (Rajpaul et al. 2015) on ``[v0(t), dv_act(t)]``.

    Models both the in-phase convective-blueshift term ``V_c G(t)`` and the 90-degree
    phase-shifted rotational starspot term ``V_r dG/dt(t)`` by coupling ``v0(t)`` with
    ``PRISM-RV``'s strictly planet-blind activity proxy ``dv_act(t) = L_c G(t)``.

    Supports multi-spectrograph inputs via ``instrument_labels`` (exact per-instrument
    offset marginalization on both ``v0`` and ``dv_act``). When ``candidate_period_days``
    is provided, also fits a joint Planet + Multi-Output GP model and returns ``delta_bic_vs_activity``.
    """
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    v0 = np.asarray(v0_m_s, dtype=np.float64).reshape(-1)
    act = np.asarray(dv_act_m_s, dtype=np.float64).reshape(-1)
    n = int(t.size)
    if n < 8 or v0.size != n or act.size != n:
        raise ValueError(f"fit_multi_output_gp requires matching arrays with N >= 8, got N={n}")

    t_rel = t - float(t[0])
    dt = t_rel[:, None] - t_rel[None, :]
    if instrument_labels is None:
        labels = np.full(n, "INST0", dtype=object)
    else:
        labels = np.asarray(instrument_labels).reshape(-1)
    uniq_insts, inv = np.unique(labels, return_inverse=True)
    m_inst = int(uniq_insts.size)

    # Compute within-instrument scatter (unaffected by arbitrary cross-instrument RV offsets!)
    v0_w = v0.copy()
    act_w = act.copy()
    for m_i in range(m_inst):
        sel = inv == m_i
        v0_w[sel] -= float(np.median(v0_w[sel]))
        act_w[sel] -= float(np.median(act_w[sel]))
    v_std = float(np.clip(np.std(v0_w), 0.5, 25.0))
    act_std = float(np.clip(np.std(act_w), 0.2, 25.0))
    err_v = np.asarray(rv_err_m_s, dtype=np.float64).reshape(-1) if rv_err_m_s is not None else np.full(n, 0.5)
    err_a = np.asarray(act_err_m_s, dtype=np.float64).reshape(-1) if act_err_m_s is not None else np.full(n, max(0.15 * act_std, 0.1))

    # Offset design matrix for both v0 (top N rows) and act (bottom N rows): [2N, 2*M]
    D = np.zeros((n, m_inst), dtype=np.float64)
    D[np.arange(n), inv] = 1.0
    H_null = np.zeros((2 * n, 2 * m_inst), dtype=np.float64)
    H_null[:n, :m_inst] = D
    H_null[n:, m_inst:] = D
    y_joint = np.concatenate([v0, act])

    def _bic(logl: float, k: int) -> float:
        return float(k * np.log(max(2 * n, 2)) - 2.0 * logl)

    # 1. Activity-only Multi-Output GP: 8 GP hyperparams + 2*M offsets
    best_act = (-1e12, None, None, None, None)
    for pr_init in p_rot_grid_days:
        x0 = np.array([
            0.8 * v_std,
            0.5 * v_std,
            np.log(max(act_std, 0.2)),
            np.log(max(2.0 * pr_init, 30.0)),
            np.log(pr_init),
            np.log(1.5),
            np.log(max(0.4 * v_std, 0.3)),
            np.log(max(0.3 * act_std, 0.15)),
        ], dtype=np.float64)
        res = minimize(
            lambda p: -_mogp_profile_eval(t_rel, dt, y_joint, err_v, err_a, H_null, p)[0],
            x0=x0,
            method="Nelder-Mead",
            options={"maxiter": 600},
        )
        ll, beta, rv_act_p, rv_act_b = _mogp_profile_eval(t_rel, dt, y_joint, err_v, err_a, H_null, res.x)
        if ll > best_act[0]:
            best_act = (ll, res.x.copy(), beta, rv_act_p, rv_act_b)

    ll_act, x_act, beta_act, rv_act_post, rv_act_blind = best_act
    assert x_act is not None and beta_act is not None and rv_act_post is not None and rv_act_blind is not None
    v0_off_act = D @ beta_act[:m_inst]
    rv_clean_act = (v0 - v0_off_act) - rv_act_post
    rv_clean_blind = (v0 - v0_off_act) - rv_act_blind
    bic_act = _bic(ll_act, 8 + 2 * m_inst)

    out: dict[str, Any] = {
        "n_epochs": n,
        "n_instruments": m_inst,
        "activity_only": {
            "logL": float(ll_act),
            "bic": float(bic_act),
            "v_c_m_s": float(x_act[0]),
            "v_r_m_s_day": float(x_act[1]),
            "l_c_m_s": float(np.exp(x_act[2])),
            "lengthscale_days": float(np.exp(x_act[3])),
            "p_rot_days": float(np.exp(x_act[4])),
            "gamma": float(np.exp(x_act[5])),
            "jitter_rv_m_s": float(np.exp(x_act[6])),
            "jitter_act_m_s": float(np.exp(x_act[7])),
            "rv_activity_pred_m_s": rv_act_post,
            "rv_clean_m_s": rv_clean_act,
            "resid_rms_m_s": float(np.std(rv_clean_act)),
            "rv_activity_blind_m_s": rv_act_blind,
            "rv_clean_blind_m_s": rv_clean_blind,
            "blind_resid_rms_m_s": float(np.std(rv_clean_blind)),
        },
    }

    # 2. Optional Joint Planet + Multi-Output GP (Keplerian [A, B] ONLY on v0, zero on act!)
    if candidate_period_days is not None:
        p0 = float(candidate_period_days)
        p_lo, p_hi = max(1.5, 0.94 * p0), 1.06 * p0

        def _H_planet(per: float) -> np.ndarray:
            phi = 2.0 * np.pi * t_rel / per
            H = np.zeros((2 * n, 2 * m_inst + 2), dtype=np.float64)
            H[:, : 2 * m_inst] = H_null
            H[:n, 2 * m_inst] = np.cos(phi)
            H[:n, 2 * m_inst + 1] = np.sin(phi)
            return H

        def _joint_nll(p_all: np.ndarray) -> float:
            per = float(p_all[0])
            if not (p_lo <= per <= p_hi):
                return 1e12
            return -_mogp_profile_eval(t_rel, dt, y_joint, err_v, err_a, _H_planet(per), p_all[1:])[0]

        x0_j = np.concatenate([[p0], x_act])
        res_j = minimize(_joint_nll, x0=x0_j, method="Nelder-Mead", options={"maxiter": 800})
        p_fit = float(res_j.x[0])
        H_j = _H_planet(p_fit)
        ll_j, beta_j, rv_act_j, _ = _mogp_profile_eval(t_rel, dt, y_joint, err_v, err_a, H_j, res_j.x[1:])
        assert beta_j is not None and rv_act_j is not None
        k_fit = float(np.hypot(beta_j[2 * m_inst], beta_j[2 * m_inst + 1]))
        v0_off_j = D @ beta_j[:m_inst]
        kep_j = H_j[:n, 2 * m_inst :] @ beta_j[2 * m_inst :]
        rv_clean_j = (v0 - v0_off_j) - rv_act_j
        resid_j = rv_clean_j - kep_j
        bic_j = _bic(ll_j, 8 + 2 * m_inst + 3)
        out["planet_plus_mogp"] = {
            "logL": float(ll_j),
            "bic": float(bic_j),
            "period_days": p_fit,
            "k_m_s": k_fit,
            "v_c_m_s": float(res_j.x[1]),
            "v_r_m_s_day": float(res_j.x[2]),
            "p_rot_days": float(np.exp(res_j.x[5])),
            "rv_activity_pred_m_s": rv_act_j,
            "rv_clean_m_s": rv_clean_j,
            "resid_rms_m_s": float(np.std(resid_j)),
            "delta_bic_vs_activity": float(bic_j - bic_act),
        }

    return out


CANDIDATE_TAG_NEW = "NEW_CANDIDATE"
CANDIDATE_TAG_KNOWN = "KNOWN_CANDIDATE"
CANDIDATE_TAG_NON = "NON_CANDIDATE"


def candidate_status_tag(*, is_candidate: bool, is_known_host: bool = False) -> str:
    """Return a standardized filename prefix indicating candidate & archive status.

    Returns one of:
      - ``'NEW_CANDIDATE'``: passes vetting and not listed in NASA / exoplanet.eu.
      - ``'KNOWN_CANDIDATE'``: passes vetting (or skipped as known host) and listed in NASA / exoplanet.eu.
      - ``'NON_CANDIDATE'``: does not pass candidate vetting.
    """
    if not is_candidate:
        return CANDIDATE_TAG_NON
    return CANDIDATE_TAG_KNOWN if is_known_host else CANDIDATE_TAG_NEW


def format_candidate_filename(
    star_id: str,
    suffix: str,
    *,
    is_candidate: bool,
    is_known_host: bool = False,
) -> str:
    """Build a candidate output filename prefixed with its status indicator.

    Example: ``NEW_CANDIDATE_HD125881_stage2_vetting.json``.
    """
    tag = candidate_status_tag(is_candidate=is_candidate, is_known_host=is_known_host)
    clean_star = str(star_id).strip()
    clean_suffix = str(suffix).lstrip("_")
    return f"{tag}_{clean_star}_{clean_suffix}" if clean_suffix else f"{tag}_{clean_star}"


def is_stage2_candidate(
    gls_fap: float,
    stage2_models: dict[str, Any],
    *,
    max_fap: float = 1e-3,
    max_delta_bic_kep_vs_gp: float = 0.0,
    max_delta_bic_gp_plus_pl_vs_gp: float = -2.0,
    mogp_delta_bic: float | None = None,
    max_mogp_delta_bic: float = -5.0,
) -> bool:
    """Classify whether a Stage 2 vetting result qualifies as a planetary candidate."""
    if not np.isfinite(gls_fap) or float(gls_fap) > float(max_fap):
        return False
    dbic_kep_gp = float(stage2_models.get("delta_bic_keplerian_vs_gp", np.inf))
    dbic_gp_pl = float(stage2_models.get("qp_gp_plus_planet", {}).get("delta_bic_vs_gp", np.inf))
    if dbic_kep_gp <= float(max_delta_bic_kep_vs_gp):
        return True
    if dbic_gp_pl <= float(max_delta_bic_gp_plus_pl_vs_gp):
        return True
    if mogp_delta_bic is not None and np.isfinite(mogp_delta_bic) and float(mogp_delta_bic) <= float(max_mogp_delta_bic):
        return True
    return False
