"""Shared preprocessing helpers for PRISM-RV training and blind exoplanet hunts."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.forward_model import fourier_doppler_shift_1d
from prism_rv.metrics import compute_gls_periodogram
from prism_rv.orbits import estimate_planet_mass_sini, fit_circular_semi_amplitude

HARPS_FIBER_UPGRADE_BJD = 2457170.0  # May 2015 HARPS octagonal fiber upgrade (Lo Curto+2015)


def load_clean_orders(store: RVMemmapStore) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Load orders with >=98% valid DQ coverage and floor extreme sigma outliers."""
    flux_raw = np.array(store.flux_obs, dtype=np.float32, copy=True)
    sig_raw = np.array(store.sigma_flux, dtype=np.float32, copy=True)
    dq_raw = np.array(store.dq_mask, dtype=np.float32, copy=True)
    good_orders = [o for o in range(flux_raw.shape[1]) if float(np.mean(dq_raw[:, o, :])) >= 0.98]
    if not good_orders:
        good_orders = list(range(flux_raw.shape[1]))
    flux = flux_raw[:, good_orders, :]
    sig = sig_raw[:, good_orders, :].copy()
    dq = dq_raw[:, good_orders, :]
    for o_i in range(sig.shape[1]):
        med_s = float(np.median(sig[:, o_i, :]))
        sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * med_s))
    return flux, sig, dq, good_orders


def align_harps_fiber_offset(bjd: np.ndarray, rv: np.ndarray) -> np.ndarray:
    """Remove known pre/post-May-2015 HARPS fiber-upgrade constant RV offset (Lo Curto+2015)."""
    out = np.asarray(rv, dtype=np.float64).copy()
    pre = bjd < HARPS_FIBER_UPGRADE_BJD
    post = ~pre
    if int(np.sum(pre)) >= 5 and int(np.sum(post)) >= 5:
        out[pre] -= float(np.median(out[pre]))
        out[post] -= float(np.median(out[post]))
    else:
        out -= float(np.median(out))
    return out


def compute_template(flux: np.ndarray, dq: np.ndarray) -> torch.Tensor:
    """Compute a robust per-pixel median stellar template over valid DQ pixels."""
    f_masked = np.where(dq > 0.5, flux, np.nan)
    tpl = np.nanmedian(f_masked, axis=0)
    tpl = np.where(np.isfinite(tpl), tpl, 1.0).astype(np.float32)
    return torch.from_numpy(tpl)


def select_clean_template_epochs(
    flux: np.ndarray,
    dq: np.ndarray,
    *,
    order_snr: np.ndarray | None = None,
    min_valid_frac: float = 0.90,
    min_snr: float = 15.0,
    min_epochs: int = 5,
) -> np.ndarray:
    """Select high-quality epochs for template construction, masking flares/corrupted frames.

    Rejects epochs with poor DQ coverage, non-finite median flux, extreme flux excursions
    (>6 MAD from the cohort median), or very low SNR when enough clean epochs remain.
    """
    n_epochs = int(flux.shape[0])
    valid_frac = np.mean(dq > 0.5, axis=(1, 2))
    finite_ok = np.all(np.isfinite(flux) | (dq <= 0.5), axis=(1, 2))
    ep_med = np.nanmedian(np.where(dq > 0.5, flux, np.nan), axis=(1, 2))
    med_all = float(np.nanmedian(ep_med)) if np.any(np.isfinite(ep_med)) else 1.0
    mad_ep = max(1.4826 * float(np.nanmedian(np.abs(ep_med - med_all))), 1e-3)
    flux_ok = np.isfinite(ep_med) & (np.abs(ep_med - med_all) <= 6.0 * mad_ep)

    mask = (valid_frac >= float(min_valid_frac)) & finite_ok & flux_ok
    if order_snr is not None:
        snr_arr = np.asarray(order_snr, dtype=np.float64).reshape(-1)
        if snr_arr.size == n_epochs:
            snr_ok = np.isfinite(snr_arr) & (snr_arr >= float(min_snr))
            if int(np.sum(mask & snr_ok)) >= int(min_epochs):
                mask = mask & snr_ok

    if int(np.sum(mask)) < int(min_epochs):
        return np.ones(n_epochs, dtype=bool)
    return mask


def compute_two_pass_template(
    flux: np.ndarray,
    sig: np.ndarray,
    dq: np.ndarray,
    grid: LogLambdaGridSpec,
    *,
    epoch_mask: np.ndarray | None = None,
    v0_init: np.ndarray | None = None,
    max_shift_m_s: float = 5000.0,
) -> torch.Tensor:
    """Two-pass Doppler-aligned median template to prevent high-K Keplerian smearing.

    Pass 1 builds an initial ``nanmedian`` template on ``epoch_mask``; Pass 2 shifts each
    valid spectrum back by ``-v0(t)`` in ``float64`` Fourier space before recomputing the
    median template, eliminating line-broadening circularity even for large-amplitude planets.
    """
    mask = np.ones(flux.shape[0], dtype=bool) if epoch_mask is None else np.asarray(epoch_mask, dtype=bool)
    if int(np.sum(mask)) < 3:
        mask = np.ones(flux.shape[0], dtype=bool)

    f_sub = np.asarray(flux[mask], dtype=np.float32)
    s_sub = np.asarray(sig[mask], dtype=np.float32)
    dq_sub = np.asarray(dq[mask], dtype=np.float32)

    if v0_init is None:
        cur_flux = f_sub
        v_cum = np.zeros(f_sub.shape[0], dtype=np.float64)
        for _ in range(2):
            tm = TemplateMatchingBaseline(grid).fit(cur_flux, dq_sub)
            dv_step, _ = tm.predict(cur_flux, s_sub, dq_sub)
            dv_step = dv_step - float(np.median(dv_step))
            v_cum = np.clip(v_cum + dv_step, -float(max_shift_m_s), float(max_shift_m_s))
            cur_flux = fourier_doppler_shift_1d(
                torch.from_numpy(f_sub),
                torch.from_numpy(-v_cum),
                grid,
            ).numpy()
        return compute_template(cur_flux, dq_sub)

    v0_all = np.asarray(v0_init, dtype=np.float64).reshape(-1)
    v0_sub = v0_all[mask] if v0_all.size == flux.shape[0] else v0_all
    v0_sub = v0_sub - float(np.median(v0_sub))
    v0_clip = np.clip(v0_sub, -float(max_shift_m_s), float(max_shift_m_s))
    f_t = torch.from_numpy(f_sub)
    v_t = torch.from_numpy(-v0_clip.astype(np.float64))
    shifted = fourier_doppler_shift_1d(f_t, v_t, grid).numpy()
    return compute_template(shifted, dq_sub)


def iterative_planet_search(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    *,
    stellar_mass_msun: float = 1.0,
    fap_threshold: float = 1e-3,
    min_k_m_s: float = 1.8,
    max_planets: int = 3,
) -> dict[str, Any]:
    """Iterative GLS pre-whitening search (up to 3 planets) with HARPS fiber-upgrade alignment."""
    rv = align_harps_fiber_offset(bjd, rv_m_s)
    mad = max(1.4826 * float(np.median(np.abs(rv))), 0.5)
    good = np.abs(rv) <= 6.0 * mad
    if int(np.sum(good)) < 15:
        good = np.ones_like(rv, dtype=bool)
    b_g = bjd[good]
    r_cur = rv[good] - float(np.mean(rv[good]))
    init_rms = float(np.std(r_cur))

    found: list[dict[str, float]] = []
    first_gls: dict[str, Any] | None = None

    for _ in range(max_planets):
        gls = compute_gls_periodogram(b_g, r_cur, min_period_days=2.0, max_period_days=160.0, n_freqs=4000)
        if first_gls is None:
            first_gls = gls
        best_p = float(gls["best_period_days"])
        best_fap = float(gls["fap"])
        orb = fit_circular_semi_amplitude(b_g, r_cur, best_p)
        if best_fap < fap_threshold and orb["k_hat_m_s"] >= min_k_m_s:
            m_info = estimate_planet_mass_sini(orb["k_hat_m_s"], best_p, stellar_mass_msun=stellar_mass_msun)
            found.append(
                {
                    "period_days": best_p,
                    "k_hat_m_s": float(orb["k_hat_m_s"]),
                    "m_sini_earth": float(m_info["m_sini_earth"]),
                    "m_sini_jup": float(m_info["m_sini_jup"]),
                    "semi_major_axis_au": float(m_info["semi_major_axis_au"]),
                    "planet_class": str(m_info["planet_class"]),
                    "fap": best_fap,
                    "power": float(gls["max_power"]),
                }
            )
            t_rel = b_g - float(b_g[0])
            phase = 2.0 * np.pi * t_rel / best_p
            design = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
            coef, *_ = np.linalg.lstsq(design, r_cur, rcond=None)
            r_cur = r_cur - (design @ coef)
        else:
            break

    assert first_gls is not None
    top_p = found[0]["period_days"] if found else float(first_gls["best_period_days"])
    top_k = found[0]["k_hat_m_s"] if found else float(fit_circular_semi_amplitude(b_g, rv[good] - np.mean(rv[good]), top_p)["k_hat_m_s"])
    top_fap = found[0]["fap"] if found else float(first_gls["fap"])
    top_mass = estimate_planet_mass_sini(top_k, top_p, stellar_mass_msun=stellar_mass_msun)

    return {
        "rv_rms_m_s": init_rms,
        "resid_rms_m_s": float(np.std(r_cur)),
        "detected": len(found) > 0,
        "num_planets_detected": len(found),
        "planets": found,
        "best_period_days": top_p,
        "k_hat_m_s": top_k,
        **top_mass,
        "gls_fap": top_fap,
        "periods_days": first_gls["periods_days"],
        "power": first_gls["power"],
    }
