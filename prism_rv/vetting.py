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
