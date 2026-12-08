"""Gate 2: Scientific EPRV time-series, GLS periodogram, FAP, and 1D FSC metrics."""

from __future__ import annotations

from typing import Any

from astropy.timeseries import LombScargle
import numpy as np


def rv_summary_stats(
    rv_pred_m_s: np.ndarray,
    rv_true_m_s: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute RV residual RMS, MAD-scaled scatter, and mean bias (all in m/s)."""
    pred = np.asarray(rv_pred_m_s, dtype=np.float64).reshape(-1)
    if rv_true_m_s is None:
        resid = pred - float(np.mean(pred))
        bias = 0.0
    else:
        true = np.asarray(rv_true_m_s, dtype=np.float64).reshape(-1)
        diff = pred - true
        bias = float(np.mean(diff))
        resid = diff - bias
    rms = float(np.sqrt(np.mean(resid * resid)))
    med = float(np.median(resid))
    mad_sigma = float(1.4826 * np.median(np.abs(resid - med)))
    return {
        "rv_rms_m_s": rms,
        "rv_mad_sigma_m_s": mad_sigma,
        "rv_bias_m_s": bias,
    }


def compute_gls_periodogram(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    rv_err_m_s: np.ndarray | None = None,
    *,
    min_period_days: float = 2.0,
    max_period_days: float | None = None,
    n_freqs: int = 2000,
    n_bootstrap: int = 0,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute Generalized Lomb-Scargle periodogram, Baluev FAP, and optional permutation FAP."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    y = np.asarray(rv_m_s, dtype=np.float64).reshape(-1)
    t_rel = t - float(np.min(t))
    baseline = float(np.max(t_rel))
    max_p = max(baseline * 1.5, min_period_days * 2.0) if max_period_days is None else float(max_period_days)

    min_freq = 1.0 / max_p
    max_freq = 1.0 / float(min_period_days)
    freqs = np.linspace(min_freq, max_freq, int(n_freqs), dtype=np.float64)

    dy = None if rv_err_m_s is None else np.asarray(rv_err_m_s, dtype=np.float64).reshape(-1)
    ls = LombScargle(t_rel, y, dy=dy, fit_mean=True, center_data=True)
    power = np.asarray(ls.power(freqs), dtype=np.float64)
    power = np.nan_to_num(power, nan=0.0, posinf=1.0, neginf=0.0)

    best_idx = int(np.argmax(power))
    max_power = float(power[best_idx])
    best_period = float(1.0 / freqs[best_idx])
    fap = float(ls.false_alarm_probability(max_power, minimum_frequency=min_freq, maximum_frequency=max_freq, method="baluev"))
    fap = float(np.clip(fap, 0.0, 1.0))

    out: dict[str, Any] = {
        "periods_days": 1.0 / freqs,
        "freqs_inv_day": freqs,
        "power": power,
        "best_period_days": best_period,
        "max_power": max_power,
        "fap": fap,
    }

    if int(n_bootstrap) > 0:
        rng = np.random.default_rng(int(bootstrap_seed))
        exceed = 0
        for _ in range(int(n_bootstrap)):
            perm = rng.permutation(y.size)
            dy_p = None if dy is None else dy[perm]
            ls_p = LombScargle(t_rel, y[perm], dy=dy_p, fit_mean=True, center_data=True)
            p_max = float(np.max(np.nan_to_num(ls_p.power(freqs), nan=0.0)))
            if p_max >= max_power:
                exceed += 1
        out["bootstrap_fap"] = float((exceed + 1) / (int(n_bootstrap) + 1))
        out["n_bootstrap"] = int(n_bootstrap)

    return out


def compute_window_function(
    bjd: np.ndarray,
    *,
    min_period_days: float = 2.0,
    max_period_days: float | None = None,
    n_freqs: int = 2000,
) -> dict[str, Any]:
    """Compute the discrete Fourier sampling window function W(nu) in [0, 1]."""
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    t_rel = t - float(np.min(t))
    baseline = float(np.max(t_rel))
    max_p = max(baseline * 1.5, min_period_days * 2.0) if max_period_days is None else float(max_period_days)

    min_freq = 1.0 / max_p
    max_freq = 1.0 / float(min_period_days)
    freqs = np.linspace(min_freq, max_freq, int(n_freqs), dtype=np.float64)

    phases = -2.0 * np.pi * np.outer(freqs, t_rel)
    w_complex = np.mean(np.exp(1j * phases), axis=1)
    w_power = np.abs(w_complex) ** 2
    periods = 1.0 / freqs
    best_idx = int(np.argmax(w_power))
    return {
        "periods_days": periods,
        "freqs_inv_day": freqs,
        "window_power": w_power,
        "peak_period_days": float(periods[best_idx]),
        "peak_power": float(w_power[best_idx]),
    }


def rotation_harmonic_power(
    periods_days: np.ndarray,
    power: np.ndarray,
    *,
    rotation_period_days: float = 25.4,
    tol_frac: float = 0.06,
) -> dict[str, float]:
    """Measure peak GLS power near stellar rotation period and its harmonics."""
    p = np.asarray(periods_days, dtype=np.float64)
    pw = np.asarray(power, dtype=np.float64)
    res: dict[str, float] = {}
    for label, target in (
        ("prot_power", rotation_period_days),
        ("prot_half_power", rotation_period_days / 2.0),
        ("prot_third_power", rotation_period_days / 3.0),
    ):
        mask = np.abs(p - target) <= tol_frac * target
        res[label] = float(np.max(pw[mask])) if np.any(mask) else 0.0
    res["prot_harmonics_max_power"] = max(res.values())
    return res


def fourier_spectral_correlation_1d(
    pred: np.ndarray,
    target: np.ndarray,
    *,
    dq_mask: np.ndarray | None = None,
    num_bins: int = 16,
) -> dict[str, Any]:
    """1D Fourier Spectral Correlation (1D analogue of 2D FRC) across velocity frequencies."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError(f"pred shape {p.shape} != target shape {t.shape}")
    if dq_mask is not None:
        m = (np.asarray(dq_mask) > 0.5).astype(np.float64)
        p = (p - np.mean(p)) * m
        t = (t - np.mean(t)) * m
    else:
        p = p - np.mean(p, axis=-1, keepdims=True)
        t = t - np.mean(t, axis=-1, keepdims=True)

    fp = np.fft.rfft(p, axis=-1)
    ft = np.fft.rfft(t, axis=-1)
    n_f = fp.shape[-1]
    edges = np.linspace(1, n_f, int(num_bins) + 1, dtype=int)

    fsc_vals: list[float] = []
    k_centers: list[float] = []
    for i in range(int(num_bins)):
        lo, hi = int(edges[i]), int(edges[i + 1])
        if hi <= lo:
            continue
        num = float(np.real(np.sum(fp[..., lo:hi] * np.conj(ft[..., lo:hi]))))
        den = float(
            np.sqrt(
                np.sum(np.abs(fp[..., lo:hi]) ** 2) * np.sum(np.abs(ft[..., lo:hi]) ** 2)
            )
        )
        fsc_vals.append(num / max(den, 1e-12))
        k_centers.append(0.5 * (lo + hi) / float(n_f - 1))

    fsc_arr = np.asarray(fsc_vals, dtype=np.float64)
    k_arr = np.asarray(k_centers, dtype=np.float64)
    below = np.where(fsc_arr < 0.5)[0]
    k_05 = float(k_arr[below[0]]) if below.size > 0 else 1.0
    return {
        "k_norm": k_arr.tolist(),
        "fsc": fsc_arr.tolist(),
        "fsc_mean": float(np.mean(fsc_arr)) if fsc_arr.size else 0.0,
        "fsc_k05": k_05,
    }
