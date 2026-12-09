"""Multi-spectrograph RV fusion for PRISM-RV (HARPS, ESPRESSO, HARPS-N, CORALIE, ...).

Stitches observations of a single star across arbitrary high-resolution echelle
spectrographs (and instrumental fiber upgrades such as HARPS May 2015) while:

1. Constructing an independent frozen reference template ``s_{0,m}`` per instrument
   segment so LSF/resolution differences (e.g. R=140,000 ESPRESSO vs R=115,000 HARPS
   vs R=60,000 CORALIE) never leak into ``fwhm_mean`` or ``bis_mean``.
2. Running the single pretrained ``PRISM-RV`` checkpoint (with blue-order Ca II H&K
   SNR gating and automatic optical-only ``v9-moe`` fallback when blue coverage is absent).
3. Providing an exact weighted multi-instrument Generalized Lomb-Scargle periodogram
   (``multi_instrument_gls``) that marginalizes per-instrument RV zero-point offsets
   ``c_m`` simultaneously with ``A cos(wt) + B sin(wt)`` at every trial frequency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX
from prism_rv.preprocess import HARPS_FIBER_UPGRADE_BJD, compute_template, load_clean_orders

# Known major optical/fiber upgrade BJDs per spectrograph where LSF and RV zero-point jump
INSTRUMENT_UPGRADE_BJDS: dict[str, tuple[float, ...]] = {
    "HARPS": (HARPS_FIBER_UPGRADE_BJD,),             # May 2015 octagonal fiber upgrade
    "CORALIE": (2454250.0, 2456970.0),               # June 2007 (C07) & Nov 2014 (C14) upgrades
    "SOPHIE_HR": (2455730.0,),                       # June 2011 SOPHIE+ octagonal fiber upgrade
}


@dataclass
class SpectrographDataset:
    """In-memory multi-order spectral time series from a single spectrograph."""

    instrument: str
    grid: LogLambdaGridSpec
    bjd: np.ndarray
    flux: np.ndarray
    sigma_flux: np.ndarray
    dq_mask: np.ndarray
    epoch_cond: np.ndarray
    cahk_s_index: np.ndarray | None = None
    cahk_snr: np.ndarray | None = None
    rv_err_m_s: np.ndarray | None = None

    @classmethod
    def from_memmap_dir(
        cls,
        star_dir: Path | str,
        *,
        instrument: str | None = None,
        max_orders: int = 15,
    ) -> "SpectrographDataset":
        """Load one staged memmap directory into a ``SpectrographDataset``."""
        p = Path(star_dir)
        st = RVMemmapStore(p)
        f, sig, dq, _ = load_clean_orders(st)
        if max_orders > 0 and f.shape[1] > max_orders:
            f, sig, dq = f[:, :max_orders, :], sig[:, :max_orders, :], dq[:, :max_orders, :]
        bjd = np.asarray(st.bjd, dtype=np.float64)
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

        cahk: np.ndarray | None = None
        cahk_p = p / "cahk_s_index.npy"
        if cahk_p.exists():
            arr = np.asarray(np.load(cahk_p), dtype=np.float64).reshape(-1)
            if arr.size == bjd.size and int(np.sum(np.isfinite(arr) & (arr > 0.0))) >= 3:
                cahk = arr

        cahk_snr: np.ndarray | None = None
        snr_p = p / "cahk_snr.npy"
        if snr_p.exists():
            arr_sn = np.asarray(np.load(snr_p), dtype=np.float64).reshape(-1)
            if arr_sn.size == bjd.size and int(np.sum(np.isfinite(arr_sn) & (arr_sn > 0.0))) >= 3:
                cahk_snr = arr_sn

        inst_name = instrument or str(st.manifest.get("instrument", "HARPS"))
        return cls(
            instrument=inst_name,
            grid=st.grid,
            bjd=bjd,
            flux=f,
            sigma_flux=sig,
            dq_mask=dq,
            epoch_cond=ec,
            cahk_s_index=cahk,
            cahk_snr=cahk_snr,
        )


@dataclass
class MultiSpectrographResult:
    """Stitched multi-instrument PRISM-RV output for one star."""

    bjd: np.ndarray
    rv_m_s: np.ndarray
    v0_m_s: np.ndarray
    dv_act_m_s: np.ndarray
    rv_err_m_s: np.ndarray
    instrument_labels: np.ndarray
    per_instrument: dict[str, dict[str, Any]] = field(default_factory=dict)


def _estimate_segment_rv_err(rv_m_s: np.ndarray, order_snr: np.ndarray) -> np.ndarray:
    """Robust per-epoch uncertainty scaled inversely with SNR, floored by empirical scatter."""
    rv = np.asarray(rv_m_s, dtype=np.float64)
    rv_c = rv - float(np.median(rv))
    mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.35)
    snr = np.clip(np.asarray(order_snr, dtype=np.float64), 10.0, 600.0)
    med_snr = max(float(np.median(snr)), 10.0)
    # Inverse-SNR relative scaling normalized to median segment scatter
    return np.clip(mad * (med_snr / snr), 0.25, 25.0)


def multi_instrument_gls(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    instrument_labels: np.ndarray,
    *,
    rv_err_m_s: np.ndarray | None = None,
    min_period_days: float = 1.5,
    max_period_days: float | None = None,
    n_freqs: int = 8000,
) -> dict[str, Any]:
    """Weighted Generalized Lomb-Scargle periodogram with exact per-instrument RV offsets.

    At every trial frequency ``omega``, solves the exact weighted linear least-squares
    system:

        ``rv(t) = A cos(omega t) + B sin(omega t) + sum_m c_m * 1[inst(t) == m]``

    and compares against the offset-only null model ``rv(t) = sum_m c_m * 1[inst(t) == m]``
    using the normalized power ``p(omega) = 1 - chi2(omega) / chi2_0`` and Baluev/Zechmeister
    analytical false-alarm probability (FAP).
    """
    t = np.asarray(bjd, dtype=np.float64).reshape(-1)
    y = np.asarray(rv_m_s, dtype=np.float64).reshape(-1)
    labels = np.asarray(instrument_labels).reshape(-1)
    n = t.size
    if n < 5:
        return {
            "best_period_days": float("nan"),
            "best_power": 0.0,
            "fap": 1.0,
            "k_hat_m_s": 0.0,
            "offsets_m_s": {},
            "resid_rms_m_s": float(np.std(y)) if n > 0 else float("nan"),
        }

    if rv_err_m_s is None:
        w = np.ones(n, dtype=np.float64)
    else:
        err = np.clip(np.asarray(rv_err_m_s, dtype=np.float64).reshape(-1), 0.1, 1e3)
        w = 1.0 / (err * err)
    w = w / np.sum(w)

    uniq_insts, inv = np.unique(labels, return_inverse=True)
    m_inst = uniq_insts.size
    # Instrument indicator matrix D [N, M]
    D = np.zeros((n, m_inst), dtype=np.float64)
    D[np.arange(n), inv] = 1.0

    # Null model: per-instrument weighted means
    w_inst = np.maximum((D * w[:, None]).sum(axis=0), 1e-18)
    y_mean_inst = (D * (w * y)[:, None]).sum(axis=0) / w_inst
    y_null_resid = y - y_mean_inst[inv]
    chi2_0 = float(np.sum(w * y_null_resid * y_null_resid))
    if chi2_0 <= 1e-18:
        return {
            "best_period_days": float("nan"),
            "best_power": 0.0,
            "fap": 1.0,
            "k_hat_m_s": 0.0,
            "offsets_m_s": {str(k): float(v) for k, v in zip(uniq_insts, y_mean_inst)},
            "resid_rms_m_s": 0.0,
        }

    t0 = float(t[0])
    t_rel = t - t0
    span = max(float(np.max(t_rel) - np.min(t_rel)), 1.0)
    p_max = float(max_period_days) if max_period_days is not None else max(2.0 * span, min_period_days * 2.0)
    f_min = 1.0 / max(p_max, min_period_days + 1e-3)
    f_max = 1.0 / max(float(min_period_days), 1e-3)
    freqs = np.linspace(f_min, f_max, int(n_freqs), dtype=np.float64)

    # Project cos/sin orthogonal to the instrument indicator subspace D (exact Frisch-Waugh-Lovell!)
    # This reduces every frequency to a 2x2 linear solve -> fast & fully vectorized!
    best_p = 0.0
    best_f = float(freqs[0])
    wy = w * y_null_resid

    chunk = 1024
    for i0 in range(0, freqs.size, chunk):
        f_sub = freqs[i0 : i0 + chunk]
        ph = (2.0 * np.pi) * t_rel[:, None] * f_sub[None, :]  # [N, F]
        C = np.cos(ph)
        S = np.sin(ph)

        # Subtract per-instrument weighted means from C and S
        wc = w[:, None] * C
        ws = w[:, None] * S
        c_bar = (D.T @ wc) / w_inst[:, None]  # [M, F]
        s_bar = (D.T @ ws) / w_inst[:, None]  # [M, F]
        C_orth = C - c_bar[inv, :]
        S_orth = S - s_bar[inv, :]

        # 2x2 normal equations for [A, B]
        cc = (w[:, None] * C_orth * C_orth).sum(axis=0)
        ss = (w[:, None] * S_orth * S_orth).sum(axis=0)
        cs = (w[:, None] * C_orth * S_orth).sum(axis=0)
        cy = (wy[:, None] * C_orth).sum(axis=0)
        sy = (wy[:, None] * S_orth).sum(axis=0)

        det = np.maximum(cc * ss - cs * cs, 1e-18)
        a_hat = (ss * cy - cs * sy) / det
        b_hat = (-cs * cy + cc * sy) / det
        # Reduction in weighted RSS = A*cy + B*sy
        delta_chi2 = np.clip(a_hat * cy + b_hat * sy, 0.0, chi2_0)
        power = delta_chi2 / chi2_0
        j = int(np.argmax(power))
        if float(power[j]) > best_p:
            best_p = float(power[j])
            best_f = float(f_sub[j])

    # Exact full fit at best frequency for K_hat, per-instrument offsets, and residual RMS
    ph_b = 2.0 * np.pi * t_rel * best_f
    X_full = np.column_stack([np.cos(ph_b), np.sin(ph_b), D])
    sw = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(X_full * sw, y * sw[:, 0], rcond=None)
    k_hat = float(np.hypot(coef[0], coef[1]))
    offsets = {str(k): float(v) for k, v in zip(uniq_insts, coef[2:])}
    resid = y - X_full @ coef
    resid_rms = float(np.sqrt(np.sum(w * resid * resid)))

    # Conservative Zechmeister & Kurster (2009) FAP with effective dof = N - M - 2
    dof = max(n - m_inst - 2, 1)
    n_indep = max(1.0, span * (f_max - f_min))
    p_single = float((1.0 - min(best_p, 1.0 - 1e-15)) ** (0.5 * dof))
    fap = float(min(1.0, 1.0 - (1.0 - p_single) ** n_indep)) if p_single < 1e-3 else float(min(1.0, n_indep * p_single))
    if not np.isfinite(fap):
        fap = float(min(1.0, n_indep * p_single))

    return {
        "best_period_days": float(1.0 / best_f),
        "best_power": best_p,
        "fap": fap,
        "k_hat_m_s": k_hat,
        "offsets_m_s": offsets,
        "resid_rms_m_s": resid_rms,
    }


def fuse_multi_spectrograph_star(
    datasets: Sequence[SpectrographDataset],
    moe_model: BoundedMoELinearRV,
    f_scale: torch.Tensor,
    device: torch.device,
    *,
    clean_idx: tuple[int, ...] | list[int] = V9_MOE_CLEAN_IDX,
    fallback_moe: BoundedMoELinearRV | None = None,
    fallback_f_scale: torch.Tensor | None = None,
    fallback_clean_idx: tuple[int, ...] | list[int] = V9_MOE_CLEAN_IDX,
    split_harps_fiber_upgrade: bool = True,
    min_fiber_segment_epochs: int = 8,
    eb_gain_tau: float | None = None,
) -> MultiSpectrographResult:
    """Run zero-shot PRISM-RV across multiple spectrographs for one star and fuse into one series.

    Each spectrograph (and HARPS pre/post-2015 fiber segment, when enabled) builds its own
    frozen template ``s_{0,m}`` to prevent cross-instrument LSF leakage, applies blue-order
    Ca II H&K SNR gating (falling back to ``fallback_moe`` when Ca II H&K is unavailable),
    and returns one chronologically sorted, offset-aligned multi-instrument RV time series.
    """
    if not datasets:
        raise ValueError("datasets must be non-empty")

    uses_cahk = int(moe_model.n_features) == len(clean_idx) + 1
    segments: list[tuple[str, SpectrographDataset]] = []
    for ds in datasets:
        inst_up = ds.instrument.upper()
        upgrade_cuts = INSTRUMENT_UPGRADE_BJDS.get(inst_up, ()) if split_harps_fiber_upgrade else ()
        if upgrade_cuts:
            edges = (-np.inf, *upgrade_cuts, np.inf)
            raw_segs = []
            for seg_i in range(len(edges) - 1):
                mask = (ds.bjd >= edges[seg_i]) & (ds.bjd < edges[seg_i + 1])
                if int(np.sum(mask)) >= int(min_fiber_segment_epochs):
                    raw_segs.append((seg_i, mask))
            if len(raw_segs) >= 2:
                for seg_i, mask in raw_segs:
                    idx = np.where(mask)[0]
                    if inst_up == "HARPS":
                        suffix = "_pre2015" if seg_i == 0 else "_post2015"
                    elif inst_up == "CORALIE":
                        suffix = ("_C98", "_C07", "_C14")[min(seg_i, 2)]
                    else:
                        suffix = f"_seg{seg_i}"
                    segments.append((
                        f"{ds.instrument}{suffix}",
                        SpectrographDataset(
                            instrument=f"{ds.instrument}{suffix}",
                            grid=ds.grid,
                            bjd=ds.bjd[idx],
                            flux=ds.flux[idx],
                            sigma_flux=ds.sigma_flux[idx],
                            dq_mask=ds.dq_mask[idx],
                            epoch_cond=ds.epoch_cond[idx],
                            cahk_s_index=(ds.cahk_s_index[idx] if ds.cahk_s_index is not None else None),
                            cahk_snr=(ds.cahk_snr[idx] if ds.cahk_snr is not None else None),
                            rv_err_m_s=(ds.rv_err_m_s[idx] if ds.rv_err_m_s is not None else None),
                        ),
                    ))
                continue
        segments.append((ds.instrument, ds))

    all_bjd, all_rv, all_v0, all_dv, all_err, all_lbl = [], [], [], [], [], []
    per_inst: dict[str, dict[str, Any]] = {}

    for seg_name, seg in segments:
        n_ord = int(seg.flux.shape[1])
        tpl = compute_template(seg.flux, seg.dq_mask).unsqueeze(0).to(device)
        ext = PhysicsInvariantRVModel(
            seg.grid, tpl[0].cpu(), num_orders=n_ord, hidden_dim=0, use_teff_conditioning=False, snr_gate_ref=0.0
        ).to(device).eval()

        has_cahk = seg.cahk_s_index is not None and int(np.sum(np.isfinite(seg.cahk_s_index) & (seg.cahk_s_index > 0.0))) >= 3
        if uses_cahk and not has_cahk and fallback_moe is not None and fallback_f_scale is not None:
            active_moe, active_scale, base_cidx = fallback_moe, fallback_f_scale, fallback_clean_idx
            mode_used = "v9-moe (fallback)"
        else:
            active_moe, active_scale, base_cidx = moe_model, f_scale, clean_idx
            mode_used = "v9.5 (+CaHK)" if (uses_cahk and has_cahk) else "v9-moe"

        off = n_ord - 15
        c_idx = tuple(i if i < 9 else i + off for i in base_cidx)

        rv_seg = active_moe.predict_star(
            ext,
            active_scale,
            seg.flux,
            seg.sigma_flux,
            seg.dq_mask,
            seg.epoch_cond,
            tpl,
            device,
            clean_idx=c_idx,
            cahk_s_index=seg.cahk_s_index,
            cahk_snr=seg.cahk_snr,
            bjd=None,  # Already split cleanly into per-segment templates!
            eb_gain_tau=eb_gain_tau,
        )
        # Extract v0 for exact dv_act decomposition (planet-blind activity proxy)
        with torch.no_grad():
            ext.stellar_template.copy_(tpl)
            v0_chunks = []
            for i in range(0, seg.flux.shape[0], 32):
                v0_b, _ = ext.extract_physics_features(
                    torch.from_numpy(seg.flux[i : i + 32]).to(device),
                    torch.from_numpy(seg.sigma_flux[i : i + 32]).to(device),
                    torch.from_numpy(seg.dq_mask[i : i + 32]).to(device),
                    torch.from_numpy(seg.epoch_cond[i : i + 32]).to(device),
                )
                v0_chunks.append(v0_b)
            v0_seg = torch.cat(v0_chunks, dim=0).cpu().numpy()
        dv_seg = v0_seg - rv_seg

        # Zero-center each segment's RV for quick visualization (exact GLS re-marginalizes offsets!)
        med_rv = float(np.median(rv_seg))
        rv_centered = rv_seg - med_rv
        v0_centered = v0_seg - float(np.median(v0_seg))
        err_seg = (
            np.asarray(seg.rv_err_m_s, dtype=np.float64).reshape(-1)
            if seg.rv_err_m_s is not None
            else _estimate_segment_rv_err(rv_centered, seg.epoch_cond[:, 3])
        )

        all_bjd.append(seg.bjd)
        all_rv.append(rv_centered)
        all_v0.append(v0_centered)
        all_dv.append(dv_seg - float(np.median(dv_seg)))
        all_err.append(err_seg)
        all_lbl.append(np.full(seg.bjd.shape, seg_name, dtype=object))

        rv_mad = 1.4826 * float(np.median(np.abs(rv_centered)))
        v0_mad = 1.4826 * float(np.median(np.abs(v0_centered)))
        per_inst[seg_name] = {
            "num_epochs": int(seg.bjd.size),
            "bjd_span_days": float(seg.bjd[-1] - seg.bjd[0]) if seg.bjd.size > 1 else 0.0,
            "mode_used": mode_used,
            "median_opt_snr": float(np.nanmedian(seg.epoch_cond[:, 3])),
            "median_cahk_snr": float(np.nanmedian(seg.cahk_snr)) if seg.cahk_snr is not None else float("nan"),
            "v0_mad_m_s": v0_mad,
            "rv_mad_m_s": rv_mad,
        }

    bjd_cat = np.concatenate(all_bjd)
    order = np.argsort(bjd_cat)
    return MultiSpectrographResult(
        bjd=bjd_cat[order],
        rv_m_s=np.concatenate(all_rv)[order],
        v0_m_s=np.concatenate(all_v0)[order],
        dv_act_m_s=np.concatenate(all_dv)[order],
        rv_err_m_s=np.concatenate(all_err)[order],
        instrument_labels=np.concatenate(all_lbl)[order],
        per_instrument=per_inst,
    )
