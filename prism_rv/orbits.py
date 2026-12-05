"""Gate 2: Spectrum-level Keplerian Doppler injection-recovery benchmark.

Non-negotiable anti-absorption audit for ``ncm-rv``: injects synthetic Keplerian
planetary signals directly into held-out spectra in ``ln lambda`` and measures
recovered semi-amplitude bias ``(K_hat - K) / K``, p68 scatter, GLS detection
completeness at ``FAP < 0.1%``, and null false-alarm rate.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from astropy import constants as const
import numpy as np
import torch

from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.forward_model import fourier_doppler_shift_1d
from prism_rv.metrics import compute_gls_periodogram


def solve_kepler_equation(mean_anomaly: np.ndarray, ecc: float, *, max_iter: int = 30) -> np.ndarray:
    """Solve ``M = E - e sin(E)`` via Newton-Raphson to ``< 1e-12`` precision."""
    m = np.asarray(mean_anomaly, dtype=np.float64)
    if ecc == 0.0:
        return m.copy()
    if not (0.0 <= ecc < 1.0):
        raise ValueError(f"eccentricity must be in [0, 1), got {ecc!r}")
    e_anom = m + ecc * np.sin(m)
    for _ in range(max_iter):
        f = e_anom - ecc * np.sin(e_anom) - m
        fp = 1.0 - ecc * np.cos(e_anom)
        delta = f / fp
        e_anom = e_anom - delta
        if float(np.max(np.abs(delta))) < 1e-12:
            break
    return e_anom


def keplerian_rv_m_s(
    bjd: np.ndarray,
    *,
    period_days: float,
    k_m_s: float,
    t0_bjd: float = 0.0,
    ecc: float = 0.0,
    omega_rad: float = 0.0,
) -> np.ndarray:
    """Exact Keplerian radial velocity signal in m/s."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    mean_anom = 2.0 * np.pi * ((t - float(t0_bjd)) / float(period_days))
    if ecc == 0.0:
        return float(k_m_s) * np.cos(mean_anom + float(omega_rad))
    e_anom = solve_kepler_equation(mean_anom, float(ecc))
    true_anom = 2.0 * np.arctan2(
        np.sqrt(1.0 + ecc) * np.sin(0.5 * e_anom),
        np.sqrt(1.0 - ecc) * np.cos(0.5 * e_anom),
    )
    return float(k_m_s) * (np.cos(true_anom + float(omega_rad)) + float(ecc) * np.cos(float(omega_rad)))


def inject_keplerian_into_spectra(
    flux_obs: np.ndarray,
    grid: LogLambdaGridSpec,
    bjd: np.ndarray,
    *,
    period_days: float,
    k_m_s: float,
    t0_bjd: float | None = None,
    ecc: float = 0.0,
    omega_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift observed spectra in ``ln lambda`` by an exact Keplerian RV curve."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    t0 = float(t[0]) if t0_bjd is None else float(t0_bjd)
    rv_inj = keplerian_rv_m_s(
        t,
        period_days=period_days,
        k_m_s=k_m_s,
        t0_bjd=t0,
        ecc=ecc,
        omega_rad=omega_rad,
    )
    flux_t = torch.from_numpy(np.asarray(flux_obs, dtype=np.float32))
    rv_t = torch.from_numpy(rv_inj)
    shifted = fourier_doppler_shift_1d(flux_t, rv_t, grid).numpy().astype(np.float32)
    return shifted, rv_inj


def fit_circular_semi_amplitude(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    period_days: float,
    rv_err_m_s: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact weighted linear least-squares fit of ``c0 + A cos(wt) + B sin(wt)``."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    y = np.asarray(rv_m_s, dtype=np.float64).reshape(-1)
    t_rel = t - float(t[0])
    phase = 2.0 * np.pi * t_rel / float(period_days)
    design = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
    if rv_err_m_s is not None:
        w = 1.0 / np.maximum(np.asarray(rv_err_m_s, dtype=np.float64).reshape(-1), 1e-6)
        design_w = design * w[:, None]
        y_w = y * w
    else:
        design_w = design
        y_w = y
    coef, *_ = np.linalg.lstsq(design_w, y_w, rcond=None)
    k_hat = float(np.hypot(coef[1], coef[2]))
    pred = design @ coef
    resid_rms = float(np.sqrt(np.mean((y - pred) ** 2)))
    return {
        "k_hat_m_s": k_hat,
        "offset_m_s": float(coef[0]),
        "resid_rms_m_s": resid_rms,
    }


def estimate_planet_mass_sini(
    k_m_s: float,
    period_days: float,
    *,
    stellar_mass_msun: float = 1.0,
    ecc: float = 0.0,
) -> dict[str, float | str]:
    """Compute minimum planetary mass ``M_p sin(i)`` and semi-major axis ``a`` from RV ``(K, P)``.

    Uses exact IAU 2015 constants from ``astropy.constants`` via:
        M_p sin(i) = K * sqrt(1 - e^2) * (P / (2*pi*G))^(1/3) * M_star^(2/3)
        a = (G * M_star * (P / (2*pi))^2)^(1/3)
    """
    k = abs(float(k_m_s))
    p_sec = float(period_days) * 86400.0
    if p_sec <= 0.0:
        raise ValueError(f"period_days must be positive, got {period_days!r}")
    if stellar_mass_msun <= 0.0:
        raise ValueError(f"stellar_mass_msun must be positive, got {stellar_mass_msun!r}")
    if not (0.0 <= ecc < 1.0):
        raise ValueError(f"ecc must be in [0, 1), got {ecc!r}")

    g_si = float(const.G.value)
    m_star_kg = float(stellar_mass_msun) * float(const.M_sun.value)
    m_earth_kg = float(const.M_earth.value)
    m_jup_kg = float(const.M_jup.value)
    au_m = float(const.au.value)

    m_sini_kg = k * np.sqrt(1.0 - float(ecc) ** 2) * ((p_sec / (2.0 * np.pi * g_si)) ** (1.0 / 3.0)) * (m_star_kg ** (2.0 / 3.0))
    m_earth = float(m_sini_kg / m_earth_kg)
    m_jup = float(m_sini_kg / m_jup_kg)
    a_m = (g_si * m_star_kg * (p_sec / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
    a_au = float(a_m / au_m)

    if m_earth < 0.5:
        p_class = "Sub-Earth"
    elif m_earth < 2.0:
        p_class = "Earth-mass"
    elif m_earth < 10.0:
        p_class = "Super-Earth"
    elif m_earth < 50.0:
        p_class = "Neptune-class"
    else:
        p_class = "Gas Giant"

    return {
        "m_sini_earth": m_earth,
        "m_sini_jup": m_jup,
        "semi_major_axis_au": a_au,
        "stellar_mass_msun": float(stellar_mass_msun),
        "planet_class": p_class,
    }


def run_keplerian_injection_benchmark(
    estimator_fn: Callable[[np.ndarray], np.ndarray],
    flux_obs: np.ndarray,
    grid: LogLambdaGridSpec,
    bjd: np.ndarray,
    *,
    amplitudes_m_s: Sequence[float] = (0.3, 0.5, 1.0, 2.0, 3.0),
    periods_days: Sequence[float] = (7.3, 17.1, 41.5),
    fap_threshold: float = 1e-3,
    period_tol_frac: float = 0.12,
) -> dict[str, Any]:
    """Run spectrum-level Keplerian injection-recovery across an ``(amp, period)`` grid.

    ``estimator_fn`` takes ``flux_obs`` of shape ``[N, O, L]`` and returns
    predicted radial velocities ``rv_pred_m_s`` of shape ``[N]``.
    """
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    null_rv = np.asarray(estimator_fn(flux_obs), dtype=np.float64).reshape(-1)
    null_gls = compute_gls_periodogram(t, null_rv)

    per_amp: dict[str, dict[str, float]] = {}
    all_rel_bias: list[float] = []
    all_detected: list[float] = []

    for amp in amplitudes_m_s:
        rel_biases: list[float] = []
        abs_rel_errs: list[float] = []
        detected: list[float] = []
        faps: list[float] = []

        for period in periods_days:
            injected_flux, _ = inject_keplerian_into_spectra(
                flux_obs, grid, t, period_days=float(period), k_m_s=float(amp)
            )
            rv_rec = np.asarray(estimator_fn(injected_flux), dtype=np.float64).reshape(-1)
            fit = fit_circular_semi_amplitude(t, rv_rec, float(period))
            rel_bias = (fit["k_hat_m_s"] - float(amp)) / float(amp)
            rel_biases.append(rel_bias)
            abs_rel_errs.append(abs(rel_bias))

            gls = compute_gls_periodogram(t, rv_rec)
            faps.append(float(gls["fap"]))
            p_err_frac = abs(gls["best_period_days"] - float(period)) / float(period)
            is_det = float((gls["fap"] < fap_threshold) and (p_err_frac <= period_tol_frac))
            detected.append(is_det)

        all_rel_bias.extend(rel_biases)
        all_detected.extend(detected)
        per_amp[f"{float(amp):.2f}_m_s"] = {
            "amp_bias_frac": float(np.median(rel_biases)),
            "amp_p68_err": float(np.percentile(abs_rel_errs, 68.0)),
            "completeness": float(np.mean(detected)),
            "median_fap": float(np.median(faps)),
        }

    return {
        "null_max_power": float(null_gls["max_power"]),
        "null_fap": float(null_gls["fap"]),
        "overall_amp_bias_frac": float(np.median(all_rel_bias)) if all_rel_bias else 0.0,
        "overall_amp_p68_err": float(np.percentile(np.abs(all_rel_bias), 68.0)) if all_rel_bias else 0.0,
        "overall_completeness": float(np.mean(all_detected)) if all_detected else 0.0,
        "per_amplitude": per_amp,
    }
