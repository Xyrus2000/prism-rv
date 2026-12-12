"""Pure NumPy/SciPy backend for the PRISM-RV core engine (zero PyTorch dependency).

Implements the exact same physics-informed, Doppler-gauge-invariant and
``v_sys``-invariant EPRV feature extractor and Bounded-Gate Mixture of Experts
models as :mod:`prism_rv.model` and :mod:`prism_rv.visnir_model`, using only
``numpy`` and ``scipy`` (``scipy.fft``, ``scipy.ndimage``, ``scipy.optimize``).

Key components:
  - :func:`fourier_doppler_shift_1d_np`: Exact ``float64`` reflect-padded Fourier
    phase shift (`< 1 cm/s` closure error) with optional multithreaded PocketFFT.
  - :func:`robust_masked_inpaint_1d_np`: Reflect-padded 1D local weighted average.
  - :class:`PhysicsInvariantExtractorNP`: Closed-form blaze fit, Gauss-Newton RV
    estimation, template velocity derivatives ``(d0_depth, d1, d2, d3_orth)``,
    and 45-D (or 90-D with ``T_eff``) photospheric & chromatic observables.
  - :class:`BoundedMoELinearRVNP`: 24-parameter (v9.5 +Ca II H&K) / 21-parameter
    (v9-moe) optical MoE model with analytic-gradient ``L-BFGS-B`` training and
    JSON/NPZ checkpoint serialization.
  - :class:`PRISMRVVisNIRModelNP`: 27-parameter red-optical/NIR cool-star MoE
    model for CARMENES VIS/NIR.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

from prism_rv.contracts import LogLambdaGridSpec, velocity_to_dln_lambda

V9_MOE_CLEAN_IDX: tuple[int, ...] = (0, 1, 2, 3, 40, 41)

VISNIR_FEATURE_NAMES: tuple[str, ...] = (
    "chrom_rv_slope",
    "depth_mean",
    "fwhm_mean",
    "bis_mean",
    "v_shallow_minus_deep",
    "core_fill_in",
    "halpha_rel",
    "caii_irt_rel",
)


def fourier_doppler_shift_1d_np(
    flux: np.ndarray,
    v_m_s: np.ndarray | float,
    grid: LogLambdaGridSpec,
    *,
    pad: int = 128,
    workers: int = 1,
) -> np.ndarray:
    """Exact sub-pixel Doppler shift on a uniform ``ln lambda`` grid in ``float64``.

    Positive ``v_m_s`` redshifts features toward larger ``ln lambda`` (rightward).
    Computes the phase factor in ``float64`` to guarantee `< 1 cm/s` closure error.

    Args:
        flux: Array of shape ``[L]``, ``[C, L]``, or ``[B, C, L]``.
        v_m_s: Scalar or array broadcastable to batch dimension ``[B]`` (m/s).
        grid: Uniform ``LogLambdaGridSpec`` defining ``ln_lambda_step``.
        pad: Reflect padding on each side (must exceed max ``|shift_px|``).
        workers: Number of PocketFFT worker threads (``-1`` uses all cores).
    """
    arr = np.asarray(flux)
    orig_ndim = arr.ndim
    orig_dtype = arr.dtype
    if orig_ndim == 1:
        x = arr[None, None, :]
    elif orig_ndim == 2:
        x = arr[None, :, :]
    elif orig_ndim == 3:
        x = arr
    else:
        raise ValueError(f"expected 1D/2D/3D flux array, got shape {tuple(arr.shape)}")

    b, _c, length = x.shape
    v_arr = np.asarray(v_m_s, dtype=np.float64)
    if v_arr.ndim == 0:
        v_t = np.full((b,), float(v_arr), dtype=np.float64)
    else:
        v_t = v_arr.reshape(b)

    shift_px = np.asarray(velocity_to_dln_lambda(v_t), dtype=np.float64) / float(grid.ln_lambda_step)
    max_shift = int(math.ceil(float(np.max(np.abs(shift_px))))) if b > 0 else 0
    eff_pad = min(max(int(pad), max_shift + 32), length - 1)

    x64 = x.astype(np.float64, copy=False)
    if eff_pad > 0:
        x_pad = np.pad(x64, ((0, 0), (0, 0), (eff_pad, eff_pad)), mode="reflect")
    else:
        x_pad = x64

    n_pad = x_pad.shape[-1]
    freqs = rfftfreq(n_pad, d=1.0)  # float64, [F]
    phase = -2.0 * math.pi * shift_px[:, None, None] * freqs[None, None, :]  # [B, 1, F]
    rot = np.cos(phase) + 1j * np.sin(phase)

    spec = rfft(x_pad, axis=-1, workers=workers)
    shifted_pad = irfft(spec * rot, n=n_pad, axis=-1, workers=workers)
    out = shifted_pad[..., eff_pad : eff_pad + length] if eff_pad > 0 else shifted_pad
    out = out.astype(orig_dtype, copy=False)

    if orig_ndim == 1:
        return out[0, 0]
    if orig_ndim == 2:
        return out[0]
    return out


def _shift_from_rfft(
    tpl_spec: np.ndarray,
    n_pad: int,
    eff_pad: int,
    length: int,
    v_m_s: np.ndarray,
    grid: LogLambdaGridSpec,
    *,
    workers: int = 1,
) -> np.ndarray:
    """Shift a pre-FFT'd template ``tpl_spec [1, O, F]`` by batch velocities ``v_m_s [B]``."""
    v_t = np.asarray(v_m_s, dtype=np.float64).reshape(-1)
    shift_px = np.asarray(velocity_to_dln_lambda(v_t), dtype=np.float64) / float(grid.ln_lambda_step)
    freqs = rfftfreq(n_pad, d=1.0)
    phase = -2.0 * math.pi * shift_px[:, None, None] * freqs[None, None, :]
    rot = np.cos(phase) + 1j * np.sin(phase)
    shifted_pad = irfft(tpl_spec * rot, n=n_pad, axis=-1, workers=workers)
    return shifted_pad[..., eff_pad : eff_pad + length] if eff_pad > 0 else shifted_pad


def robust_masked_inpaint_1d_np(
    flux: np.ndarray,
    dq_mask: np.ndarray,
    *,
    kernel_size: int = 11,
) -> np.ndarray:
    """Replace masked bad pixels / cosmic rays with local weighted-average flux.

    Uses ``scipy.ndimage.uniform_filter1d(..., mode="mirror")`` which matches
    PyTorch's non-repeating ``F.pad(..., mode="reflect") + F.avg_pool1d`` exactly.
    """
    f = np.asarray(flux)
    valid = (np.asarray(dq_mask) > 0.5).astype(f.dtype, copy=False)
    num = uniform_filter1d(f * valid, size=int(kernel_size), axis=-1, mode="mirror")
    den = uniform_filter1d(valid, size=int(kernel_size), axis=-1, mode="mirror")
    fallback = num / np.maximum(den, 1e-6)
    return np.where(valid > 0.5, f, fallback)


def compute_cahk_snr_gate(
    cahk_snr: np.ndarray | None,
    n_epochs: int,
    *,
    snr_ref: float = 50.0,
    slope: float = 6.0,
) -> np.ndarray:
    """Monotonic blue-order Wiener gate ``sigmoid(slope * ln(cahk_snr / snr_ref))`` in ``[0, 1]``."""
    if cahk_snr is None:
        return np.ones((int(n_epochs),), dtype=np.float32)
    arr = np.asarray(cahk_snr, dtype=np.float64).reshape(-1)
    if arr.size != int(n_epochs):
        return np.ones((int(n_epochs),), dtype=np.float32)
    ref = max(float(snr_ref), 1e-3)
    k = max(float(slope), 0.0)
    valid = np.isfinite(arr) & (arr > 0.0)
    log_ratio = np.where(valid, np.log(np.maximum(arr, 1e-6) / ref), -50.0)
    z = np.clip(k * log_ratio, -50.0, 50.0)
    gate = np.where(valid, 1.0 / (1.0 + np.exp(-z)), 0.0)
    return gate.astype(np.float32)


def compute_relative_cahk(
    s_arr: np.ndarray | None,
    n_epochs: int,
    ref_idx: np.ndarray | None = None,
    *,
    cahk_snr: np.ndarray | None = None,
    cahk_snr_ref: float = 50.0,
    cahk_snr_slope: float = 6.0,
) -> np.ndarray:
    """Instrument-independent fractional Ca II H&K S-index variation: ``(S - S_med) / S_med``."""
    if s_arr is None:
        return np.zeros((int(n_epochs),), dtype=np.float32)
    arr = np.asarray(s_arr, dtype=np.float64).reshape(-1)
    if arr.size != int(n_epochs):
        return np.zeros((int(n_epochs),), dtype=np.float32)
    sub = arr[ref_idx] if ref_idx is not None else arr
    fin = sub[np.isfinite(sub) & (sub > 0.0)]
    if fin.size < 3:
        return np.zeros((int(n_epochs),), dtype=np.float32)
    med = float(np.median(fin))
    rel = np.where(np.isfinite(arr) & (arr > 0.0), (arr - med) / max(med, 1e-6), 0.0)
    rel = np.clip(rel, -1.0, 1.0)
    if cahk_snr is not None:
        gate = compute_cahk_snr_gate(cahk_snr, int(n_epochs), snr_ref=cahk_snr_ref, slope=cahk_snr_slope)
        rel = rel * gate.astype(np.float64)
    return rel.astype(np.float32)


def compute_relative_index(
    idx_arr: np.ndarray | None,
    n_epochs: int,
    ref_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Instrument-independent fractional chromospheric index variation: ``(I - I_med) / I_med``."""
    if idx_arr is None:
        return np.zeros((int(n_epochs),), dtype=np.float32)
    arr = np.asarray(idx_arr, dtype=np.float64).reshape(-1)
    if arr.size != int(n_epochs):
        return np.zeros((int(n_epochs),), dtype=np.float32)
    sub = arr[ref_idx] if ref_idx is not None else arr
    fin = sub[np.isfinite(sub) & (sub > 0.0)]
    if fin.size < 3:
        return np.zeros((int(n_epochs),), dtype=np.float32)
    med = float(np.median(fin))
    rel = np.where(np.isfinite(arr) & (arr > 0.0), (arr - med) / max(med, 1e-6), 0.0)
    return np.clip(rel, -1.0, 1.0).astype(np.float32)


def fit_empirical_bayes_gain(
    v0_m_s: np.ndarray,
    dv_act_m_s: np.ndarray,
    *,
    bjd: np.ndarray | None = None,
    tau: float = 50.0,
    clip_range: tuple[float, float] = (0.0, 1.5),
    fiber_upgrade_bjd: float = 2457170.0,
) -> float:
    """1-parameter Empirical-Bayes per-star amplitude calibration ``gamma_star``."""
    v0 = np.asarray(v0_m_s, dtype=np.float64).reshape(-1)
    a = np.asarray(dv_act_m_s, dtype=np.float64).reshape(-1)
    if v0.size != a.size or v0.size < 6:
        return 1.0
    if bjd is not None:
        b = np.asarray(bjd, dtype=np.float64).reshape(-1)
        if b.size == v0.size:
            pre = b < float(fiber_upgrade_bjd)
            post = ~pre
            if int(np.sum(pre)) >= 2 and int(np.sum(post)) >= 2:
                v0 = v0.copy()
                v0[post] = v0[post] - (float(np.median(v0[post])) - float(np.median(v0[pre])))
    v0_c = v0 - float(np.median(v0))
    a_c = a - float(np.median(a))
    mad = max(1.4826 * float(np.median(np.abs(v0_c))), 0.5)
    m = np.isfinite(v0_c) & np.isfinite(a_c) & (np.abs(v0_c) <= 5.0 * mad)
    if int(np.sum(m)) < 6:
        return 1.0
    t_val = max(float(tau), 1e-6)
    num = float(np.dot(a_c[m], v0_c[m])) + t_val
    den = float(np.dot(a_c[m], a_c[m])) + t_val
    lo, hi = float(clip_range[0]), float(clip_range[1])
    return float(np.clip(num / max(den, 1e-6), lo, hi))


def compute_template_np(flux: np.ndarray, dq: np.ndarray) -> np.ndarray:
    """Compute a robust per-pixel median stellar template over valid DQ pixels."""
    f_masked = np.where(dq > 0.5, flux, np.nan)
    tpl = np.nanmedian(f_masked, axis=0)
    return np.where(np.isfinite(tpl), tpl, 1.0).astype(np.float32)


class PhysicsInvariantExtractorNP:
    """Pure NumPy/SciPy Doppler-gauge-invariant & ``v_sys``-invariant physics feature extractor.

    Matches :class:`prism_rv.model.PhysicsInvariantRVModel.extract_physics_features`
    while caching template velocity derivatives and reusing a single ``rfft`` of the
    stellar template across Gauss-Newton iterations.
    """

    def __init__(
        self,
        grid: LogLambdaGridSpec,
        template_init: np.ndarray,
        *,
        num_orders: int = 15,
        poly_degree: int = 2,
        edge_trim: int = 128,
        use_teff_conditioning: bool = False,
        snr_gate_ref: float = 0.0,
        adaptive_depth_bins: bool = True,
        gn_iters: int = 2,
        fft_workers: int = 1,
    ) -> None:
        self.grid = grid
        self.num_orders = int(num_orders)
        self.poly_degree = int(poly_degree)
        self.edge_trim = int(edge_trim)
        self.use_teff_conditioning = bool(use_teff_conditioning)
        self.snr_gate_ref = float(snr_gate_ref)
        self.adaptive_depth_bins = bool(adaptive_depth_bins)
        self.gn_iters = max(int(gn_iters), 2)
        self.fft_workers = int(fft_workers)

        self.base_dim = 5 + 4 + self.num_orders + 18 + 3
        self.in_dim = 2 * self.base_dim if self.use_teff_conditioning else self.base_dim

        self._deriv_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._bin_basis_cache: tuple[np.ndarray, np.ndarray, float] | None = None
        self._tpl_fft_cache: tuple[int, int, np.ndarray] | None = None
        self.stellar_template: np.ndarray = np.empty((1, 1, 1), dtype=np.float32)
        self.blaze_basis: np.ndarray = np.empty((1, 1), dtype=np.float64)
        self._blaze_pairs_T: np.ndarray = np.empty((1, 1), dtype=np.float64)
        self.order_coord: np.ndarray = np.linspace(-1.0, 1.0, self.num_orders, dtype=np.float64)
        self._oc_norm: float = float(np.sum(self.order_coord * self.order_coord)) + 1e-6

        self.set_template(template_init)

    def set_template(self, template: np.ndarray) -> None:
        """Update the frozen stellar reference template and invalidate derivative/FFT caches."""
        tpl = np.asarray(template, dtype=np.float32)
        if tpl.ndim == 1:
            tpl = tpl[None, None, :]
        elif tpl.ndim == 2:
            tpl = tpl[None, :, :]
        elif tpl.ndim != 3:
            raise ValueError(f"expected 1D/2D/3D template, got shape {tuple(tpl.shape)}")
        self.stellar_template = tpl.copy()
        length = int(self.stellar_template.shape[-1])
        x_coord = np.linspace(-1.0, 1.0, length, dtype=np.float32).astype(np.float64)
        self.blaze_basis = np.stack([x_coord**k for k in range(self.poly_degree + 1)], axis=0)
        p_dim = self.blaze_basis.shape[0]
        # Precompute [L, P*P] outer products so normal equations reduce to a single BLAS matmul
        pairs = self.blaze_basis[:, None, :] * self.blaze_basis[None, :, :]  # [P, P, L]
        self._blaze_pairs_T = np.ascontiguousarray(pairs.reshape(p_dim * p_dim, length).T)  # [L, P*P]
        self._deriv_cache = None
        self._bin_basis_cache = None
        self._tpl_fft_cache = None

    def _get_tpl_rfft(self, eff_pad: int) -> tuple[int, np.ndarray]:
        """Return cached ``(n_pad, rfft(padded_template))`` for a given ``eff_pad``."""
        if self._tpl_fft_cache is not None and self._tpl_fft_cache[0] == eff_pad:
            return self._tpl_fft_cache[1], self._tpl_fft_cache[2]
        tpl64 = self.stellar_template.astype(np.float64)
        if eff_pad > 0:
            tpl_pad = np.pad(tpl64, ((0, 0), (0, 0), (eff_pad, eff_pad)), mode="reflect")
        else:
            tpl_pad = tpl64
        n_pad = tpl_pad.shape[-1]
        spec = rfft(tpl_pad, axis=-1, workers=self.fft_workers)
        self._tpl_fft_cache = (eff_pad, n_pad, spec)
        return n_pad, spec

    def _compute_template_derivatives(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact finite-difference velocity derivatives of ``stellar_template``."""
        if self._deriv_cache is not None:
            return self._deriv_cache

        length = int(self.stellar_template.shape[-1])
        dv1 = 5.0
        dv = 250.0
        vels = np.array([+dv1, -dv1, +dv, -dv, +2.0 * dv, -2.0 * dv], dtype=np.float64)
        shift_px = np.asarray(velocity_to_dln_lambda(vels), dtype=np.float64) / float(self.grid.ln_lambda_step)
        max_shift = int(math.ceil(float(np.max(np.abs(shift_px)))))
        eff_pad = min(max(128, max_shift + 32), length - 1)
        n_pad, tpl_spec = self._get_tpl_rfft(eff_pad)

        # Shift once in batch from a single template FFT, matching float32->float64 cast in PyTorch
        shifted = _shift_from_rfft(
            tpl_spec, n_pad, eff_pad, length, vels, self.grid, workers=self.fft_workers
        ).astype(np.float32).astype(np.float64)
        sp1, sm1, s_p1, s_m1, s_p2, s_m2 = (shifted[i : i + 1] for i in range(6))

        s0 = self.stellar_template.astype(np.float64)
        d1 = (sp1 - sm1) / (2.0 * dv1)
        d2 = (s_p1 - 2.0 * s0 + s_m1) / (dv * dv)
        d3 = (s_p2 - 2.0 * s_p1 + 2.0 * s_m1 - s_m2) / (2.0 * dv * dv * dv)

        # Gram-Schmidt orthogonalize d3 against d1 per order
        num = np.sum(d3 * d1, axis=-1, keepdims=True)
        den = np.maximum(np.sum(d1 * d1, axis=-1, keepdims=True), 1e-24)
        d3_orth = d3 - (num / den) * d1

        d0_depth = 1.0 - s0
        d0_depth = d0_depth - np.mean(d0_depth, axis=-1, keepdims=True)

        self._deriv_cache = (d0_depth, d1, d2, d3_orth)
        return self._deriv_cache

    def _fit_blaze(self, ratio_obs: np.ndarray, dq_mask: np.ndarray) -> np.ndarray:
        b, o, length = ratio_obs.shape
        trim = min(self.edge_trim, length // 8)
        valid = (dq_mask > 0.5).astype(np.float64)
        valid[..., :trim] = 0.0
        valid[..., length - trim :] = 0.0

        basis = self.blaze_basis  # [P, L] float64
        p_dim = basis.shape[0]
        y = ratio_obs.astype(np.float64, copy=False)

        # Single BLAS matmul for normal equations (avoids [B, O, P, L] temporary)
        ata = (valid.reshape(b * o, length) @ self._blaze_pairs_T).reshape(b, o, p_dim, p_dim)
        ata += 1e-6 * np.eye(p_dim, dtype=np.float64)[None, None, :, :]
        atb = ((valid * y).reshape(b * o, length) @ basis.T).reshape(b, o, p_dim)
        coef = np.linalg.solve(ata, atb[..., None])[..., 0]
        blaze = (coef.reshape(b * o, p_dim) @ basis).reshape(b, o, length)
        return np.clip(blaze, 0.5, 1.5).astype(ratio_obs.dtype, copy=False)

    def _initial_gauss_newton_rv(
        self,
        deblazed: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray,
        ds_dv: np.ndarray,
        *,
        num_iters: int = 2,
    ) -> np.ndarray:
        b, _o, length = deblazed.shape
        trim = min(self.edge_trim, length // 8)
        sl = slice(trim, length - trim)

        sig_sl = np.maximum(sigma_flux[..., sl].astype(np.float64), 1e-5)
        w = (dq_mask[..., sl] > 0.5).astype(np.float64) / (sig_sl * sig_sl)
        d64 = ds_dv[..., sl]
        den = np.maximum(np.sum(w * d64 * d64, axis=(-2, -1)), 1e-18)

        v_cur = np.zeros((b,), dtype=np.float64)
        deblazed_sl = deblazed[..., sl]
        for it in range(num_iters):
            shift_px = np.asarray(velocity_to_dln_lambda(v_cur), dtype=np.float64) / float(self.grid.ln_lambda_step)
            max_shift = int(math.ceil(float(np.max(np.abs(shift_px))))) if b > 0 else 0
            eff_pad = min(max(128, max_shift + 32), length - 1)
            n_pad, tpl_spec = self._get_tpl_rfft(eff_pad)
            s_cur = _shift_from_rfft(
                tpl_spec, n_pad, eff_pad, length, v_cur, self.grid, workers=self.fft_workers
            ).astype(np.float32)

            diff = (deblazed_sl - s_cur[..., sl]).astype(np.float64)
            if it > 0:
                clip = (np.abs(diff) <= 4.0 * sig_sl).astype(np.float64)
                w_eff = w * clip
                den_eff = np.maximum(np.sum(w_eff * d64 * d64, axis=(-2, -1)), 1e-18)
                v_cur = v_cur + np.sum(w_eff * diff * d64, axis=(-2, -1)) / den_eff
            else:
                v_cur = v_cur + np.sum(w * diff * d64, axis=(-2, -1)) / den
        return v_cur

    def _get_depth_bin_matrices(
        self,
        sl: slice,
        d0_depth: np.ndarray,
        d1: np.ndarray,
        d2: np.ndarray,
        d3_orth: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Cache ``(M_num [O*L_sl, 16], M_den [O*L_sl, 16], tpl_depth_mean)`` for BLAS bin projections."""
        if self._bin_basis_cache is not None:
            return self._bin_basis_cache

        tpl_depth = 1.0 - self.stellar_template[..., sl].astype(np.float64)  # [1, O, L_sl]
        tpl_depth_mean = float(np.mean(tpl_depth))
        if self.adaptive_depth_bins:
            p98_depth = float(np.quantile(tpl_depth.reshape(-1), 0.98))
            d_scale = float(np.clip(p98_depth / 0.70, 0.35, 1.0))
        else:
            d_scale = 1.0
        depth_edges = (
            (0.03 * d_scale, 0.18 * d_scale),
            (0.18 * d_scale, 0.35 * d_scale),
            (0.35 * d_scale, 0.60 * d_scale),
            (0.60 * d_scale, 2.00),
        )
        bases = (d1[..., sl], d0_depth[..., sl], d2[..., sl], d3_orth[..., sl])
        num_cols = []
        den_cols = []
        for lo, hi in depth_edges:
            m_bin = ((tpl_depth >= lo) & (tpl_depth < hi)).astype(np.float64)
            for b_sl in bases:
                mb = m_bin * b_sl
                num_cols.append(mb.reshape(-1))
                den_cols.append((mb * b_sl).reshape(-1))
        m_num = np.ascontiguousarray(np.stack(num_cols, axis=-1))  # [O*L_sl, 16]
        m_den = np.ascontiguousarray(np.stack(den_cols, axis=-1))  # [O*L_sl, 16]
        self._bin_basis_cache = (m_num, m_den, tpl_depth_mean)
        return self._bin_basis_cache

    def extract_physics_features(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray,
        epoch_cond: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(v0_m_s [B] float64, raw_features [B, in_dim] float32)``."""
        flux_obs = np.asarray(flux_obs, dtype=np.float32)
        sigma_flux = np.asarray(sigma_flux, dtype=np.float32)
        dq_mask = np.asarray(dq_mask, dtype=np.float32)
        epoch_cond = np.asarray(epoch_cond, dtype=np.float32)

        b_sz = int(flux_obs.shape[0])
        length = int(flux_obs.shape[-1])
        trim = min(self.edge_trim, length // 8)
        sl = slice(trim, length - trim)

        clean_in = robust_masked_inpaint_1d_np(flux_obs, dq_mask)
        ratio = clean_in / np.maximum(self.stellar_template, np.float32(0.15))
        blaze = self._fit_blaze(ratio, dq_mask)
        deblazed = clean_in / np.maximum(blaze, np.float32(0.5))

        d0_depth, d1, d2, d3_orth = self._compute_template_derivatives()
        v0 = self._initial_gauss_newton_rv(deblazed, sigma_flux, dq_mask, d1, num_iters=self.gn_iters)

        deblazed_rest = fourier_doppler_shift_1d_np(
            deblazed, -v0, self.grid, workers=self.fft_workers
        )
        r0_sl = (deblazed_rest[..., sl] - self.stellar_template[..., sl]).astype(np.float64)

        sig_sl = np.maximum(sigma_flux[..., sl].astype(np.float64), 1e-4)
        valid_inlier = ((dq_mask[..., sl] > 0.5) & (np.abs(r0_sl) <= 4.0 * sig_sl)).astype(np.float64)
        inv_sig2 = 1.0 / (sig_sl * sig_sl)
        w = valid_inlier * inv_sig2
        w_r0 = w * r0_sl

        def _proj(basis: np.ndarray) -> np.ndarray:
            b_sl = basis[..., sl]
            num = np.sum(w_r0 * b_sl, axis=-1)
            den = np.maximum(np.sum(w * (b_sl * b_sl), axis=-1), 1e-18)
            return num / den

        dv_order = np.clip(_proj(d1), -50.0, 50.0)
        c_depth = _proj(d0_depth)
        c_fwhm = _proj(d2) * 1e-6
        c_bis = _proj(d3_orth) * 1e-9
        w_sum = np.maximum(np.sum(valid_inlier, axis=-1), 1.0)
        c_rms = np.sqrt(np.maximum(np.sum(w_r0 * r0_sl, axis=-1) / w_sum, 1e-6))

        oc = self.order_coord[None, :]

        def _mean_and_slope(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m = np.mean(x, axis=-1, keepdims=True)
            s = np.sum((x - m) * oc, axis=-1, keepdims=True) / self._oc_norm
            return m, s

        _, dv_slope = _mean_and_slope(dv_order)
        depth_m, depth_s = _mean_and_slope(c_depth)
        fwhm_m, fwhm_s = _mean_and_slope(c_fwhm)
        bis_m, bis_s = _mean_and_slope(c_bis)
        rms_m, rms_s = _mean_and_slope(c_rms)

        # Depth-stratified projections via two multithreaded BLAS GEMMs ([B, O*L_sl] @ [O*L_sl, 16])
        m_num, m_den, tpl_depth_mean = self._get_depth_bin_matrices(sl, d0_depth, d1, d2, d3_orth)
        bin_nums = w_r0.reshape(b_sz, -1) @ m_num
        bin_dens = np.maximum(w.reshape(b_sz, -1) @ m_den, 1e-18)
        bin_vals = bin_nums / bin_dens  # [B, 16] ordered as 4 bins x (d1, d0, d2, d3)

        d_dv_list = [np.clip(bin_vals[:, 4 * k : 4 * k + 1], -50.0, 50.0) / 5.0 for k in range(4)]
        d_con_list = [bin_vals[:, 4 * k + 1 : 4 * k + 2] * 10.0 for k in range(4)]
        d_fwhm_list = [bin_vals[:, 4 * k + 2 : 4 * k + 3] * 1e-6 for k in range(4)]
        d_bis_list = [bin_vals[:, 4 * k + 3 : 4 * k + 4] * 1e-9 for k in range(4)]

        v_shallow_minus_deep = 0.5 * (d_dv_list[0] + d_dv_list[1] - d_dv_list[2] - d_dv_list[3])
        core_fill_in = d_con_list[3] - d_con_list[0]

        if self.snr_gate_ref > 0.0:
            snr_t = np.maximum(epoch_cond[:, 3].astype(np.float64), 10.0)[:, None]
            g_snr = (snr_t * snr_t) / (snr_t * snr_t + self.snr_gate_ref * self.snr_gate_ref)
            d_dv_list = [x * g_snr for x in d_dv_list]
            d_con_list = [x * g_snr for x in d_con_list]
            d_fwhm_list = [x * g_snr for x in d_fwhm_list]
            d_bis_list = [x * g_snr for x in d_bis_list]
            v_shallow_minus_deep = v_shallow_minus_deep * g_snr
            core_fill_in = core_fill_in * g_snr

        ec_phys = np.stack(
            [
                epoch_cond[:, 1].astype(np.float64) / 3.0,
                epoch_cond[:, 2].astype(np.float64) - 1.2,
                (epoch_cond[:, 3].astype(np.float64) - 250.0) / 100.0,
            ],
            axis=-1,
        )

        feats = np.concatenate(
            [
                dv_slope / 5.0,
                depth_m * 10.0,
                fwhm_m,
                bis_m,
                rms_m - 1.0,
                depth_s * 10.0,
                fwhm_s,
                bis_s,
                rms_s,
                dv_order / 10.0,
                *d_dv_list,
                *d_con_list,
                *d_fwhm_list,
                *d_bis_list,
                v_shallow_minus_deep,
                core_fill_in,
                ec_phys,
            ],
            axis=-1,
        ).astype(np.float32)
        feats = np.clip(np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)

        if self.use_teff_conditioning:
            z_teff = np.float32(np.clip((tpl_depth_mean - 0.12) / 0.05, -2.5, 2.5))
            feats = np.concatenate([feats, feats * z_teff], axis=-1)
        return v0, feats

    @staticmethod
    def standardize_star_features(feats: np.ndarray) -> np.ndarray:
        """Per-star robust centering (median) so cross-star baseline offsets never leak."""
        if feats.shape[0] <= 1:
            return feats
        med = np.median(feats, axis=0, keepdims=True)
        return np.clip(feats - med, -10.0, 10.0).astype(np.float32)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _softplus(x: float | np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.where(arr > 20.0, arr, np.log1p(np.exp(np.clip(arr, -50.0, 20.0))))


def _sigmoid(x: float | np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-arr))


def _huber_loss_and_grad(pred: np.ndarray, target: np.ndarray, delta: float) -> tuple[float, np.ndarray]:
    """Mean Huber loss and d(loss)/d(pred), matching ``torch.nn.functional.huber_loss``."""
    diff = pred - target
    abs_d = np.abs(diff)
    quad = abs_d <= delta
    loss_el = np.where(quad, 0.5 * diff * diff, delta * (abs_d - 0.5 * delta))
    grad_el = np.where(quad, diff, delta * np.sign(diff)) / max(pred.size, 1)
    return float(np.mean(loss_el)), grad_el


class BoundedMoELinearRVNP:
    """Pure NumPy/SciPy 24-param Bounded-Gate Mixture of 3 Spectral-Type Linear Experts."""

    def __init__(self, n_features: int = 6, n_experts: int = 3) -> None:
        self.n_features = int(n_features)
        self.n_experts = int(n_experts)
        self.teff_centers = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        self.teff_sigma = 0.75

        self.expert_weights = np.zeros((self.n_experts, self.n_features), dtype=np.float64)
        self.bias = np.zeros((1,), dtype=np.float64)
        self.snr_slope_raw = 0.5
        self.snr_shift = 0.0

    @property
    def n_params(self) -> int:
        return self.n_experts * self.n_features + 3

    def pack_params(self) -> np.ndarray:
        return np.concatenate(
            [
                self.expert_weights.reshape(-1),
                self.bias.reshape(-1),
                np.array([self.snr_slope_raw, self.snr_shift], dtype=np.float64),
            ]
        )

    def unpack_params(self, theta: np.ndarray) -> None:
        theta = np.asarray(theta, dtype=np.float64).reshape(-1)
        nw = self.n_experts * self.n_features
        self.expert_weights = theta[:nw].reshape(self.n_experts, self.n_features).copy()
        self.bias = np.array([theta[nw]], dtype=np.float64)
        self.snr_slope_raw = float(theta[nw + 1])
        self.snr_shift = float(theta[nw + 2])

    def gate_weights(
        self, z_teff: np.ndarray, snr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.asarray(z_teff, dtype=np.float64)
        s = np.asarray(snr, dtype=np.float64)
        logits = -0.5 * ((z[:, None] - self.teff_centers[None, :]) / self.teff_sigma) ** 2
        probs = _softmax(logits, axis=-1)
        slope = float(_softplus(self.snr_slope_raw))
        log_snr = np.log(np.maximum(s, 10.0) / 150.0)
        g_snr = _sigmoid(slope * (log_snr - self.snr_shift))[:, None]
        w_eff = g_snr * (probs @ self.expert_weights)
        return probs, g_snr, w_eff

    def forward(self, x_norm: np.ndarray, z_teff: np.ndarray, snr: np.ndarray) -> np.ndarray:
        _, _, w_eff = self.gate_weights(z_teff, snr)
        x_safe = np.clip(np.asarray(x_norm, dtype=np.float64), -5.0, 5.0)
        return np.sum(w_eff * x_safe, axis=-1) + self.bias[0]

    def __call__(self, x_norm: np.ndarray, z_teff: np.ndarray, snr: np.ndarray) -> np.ndarray:
        return self.forward(x_norm, z_teff, snr)

    def fit_joint_lbfgs(
        self,
        h_v0: np.ndarray,
        h_x_norm: np.ndarray,
        h_z: np.ndarray,
        h_snr: np.ndarray,
        h_tgt: np.ndarray,
        s_v0: np.ndarray,
        s_x_norm: np.ndarray,
        s_z: np.ndarray,
        s_snr: np.ndarray,
        s_tgt: np.ndarray,
        *,
        alpha: float = 0.02,
        lam_diff: float = 0.25,
        huber_delta_harps: float = 3.0,
        huber_delta_sun: float = 2.0,
        maxiter: int = 120,
    ) -> Any:
        """Fit the 24-param MoE with exact analytic gradients via ``scipy.optimize.minimize(L-BFGS-B)``.

        Matches the exact joint objective in ``scripts/train_prism_rv.py``.
        """
        # Precompute fixed RBF routing probabilities & clipped inputs outside the loop
        def _prep(x_n: np.ndarray, z: np.ndarray, snr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            z64 = np.asarray(z, dtype=np.float64)
            logits = -0.5 * ((z64[:, None] - self.teff_centers[None, :]) / self.teff_sigma) ** 2
            probs = _softmax(logits, axis=-1)
            log_snr = np.log(np.maximum(np.asarray(snr, dtype=np.float64), 10.0) / 150.0)
            x_safe = np.clip(np.asarray(x_n, dtype=np.float64), -5.0, 5.0)
            return x_safe, probs, log_snr

        hx, hp, hlog = _prep(h_x_norm, h_z, h_snr)
        sx, sp, slog = _prep(s_x_norm, s_z, s_snr)
        hv0 = np.asarray(h_v0, dtype=np.float64)
        htgt = np.asarray(h_tgt, dtype=np.float64)
        sv0 = np.asarray(s_v0, dtype=np.float64)
        stgt = np.asarray(s_tgt, dtype=np.float64)

        nw = self.n_experts * self.n_features
        ne, nf = self.n_experts, self.n_features

        # Match train_prism_rv.py initialization
        theta0 = np.zeros(nw + 3, dtype=np.float64)
        theta0[nw + 1] = 1.0  # snr_slope_raw = 1.0

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:nw].reshape(ne, nf)
            b = theta[nw]
            slope_raw = theta[nw + 1]
            shift = theta[nw + 2]

            slope = float(_softplus(slope_raw))
            dslope_draw = float(_sigmoid(slope_raw))

            def _branch(
                x_s: np.ndarray,
                probs: np.ndarray,
                log_s: np.ndarray,
                v0: np.ndarray,
                tgt: np.ndarray,
                delta: float,
            ) -> tuple[float, np.ndarray, float, float, float]:
                u = slope * (log_s - shift)
                g = _sigmoid(u)  # [N]
                lin = np.sum((probs @ w) * x_s, axis=-1)  # [N]
                dv = g * lin + b
                loss_b, dloss_dpred = _huber_loss_and_grad(v0 - dv, tgt, delta)
                # pred = v0 - dv -> dloss/ddv = -dloss/dpred
                ddv = -dloss_dpred  # [N]
                dg_du = g * (1.0 - g)
                # d(dv)/dw_{e,f} = g * probs_{n,e} * x_{n,f}
                gw = (probs.T * (ddv * g)[None, :]) @ x_s  # [E, F]
                gb = float(np.sum(ddv))
                g_slope_raw = float(np.sum(ddv * lin * dg_du * (log_s - shift))) * dslope_draw
                g_shift = float(np.sum(ddv * lin * dg_du * (-slope)))
                return loss_b, gw, gb, g_slope_raw, g_shift

            lh, gwh, gbh, gsrh, gsh = _branch(hx, hp, hlog, hv0, htgt, huber_delta_harps)
            ls, gws, gbs, gsrs, gss = _branch(sx, sp, slog, sv0, stgt, huber_delta_sun)

            w_mean = np.mean(w, axis=0, keepdims=True)
            w_diff = w - w_mean
            reg = (
                float(alpha) * float(np.sum(w_mean * w_mean))
                + float(lam_diff) * float(np.sum(w_diff * w_diff))
                + 0.02 * (slope_raw * slope_raw + shift * shift)
            )
            loss = 0.5 * lh + 0.5 * ls + reg

            gw_reg = (2.0 * float(alpha) / ne) * np.broadcast_to(w_mean, w.shape) + 2.0 * float(lam_diff) * w_diff
            gw = 0.5 * gwh + 0.5 * gws + gw_reg
            gb = 0.5 * gbh + 0.5 * gbs
            g_sr = 0.5 * gsrh + 0.5 * gsrs + 0.04 * slope_raw
            g_sh = 0.5 * gsh + 0.5 * gss + 0.04 * shift

            grad = np.empty_like(theta)
            grad[:nw] = gw.reshape(-1)
            grad[nw] = gb
            grad[nw + 1] = g_sr
            grad[nw + 2] = g_sh
            return loss, grad

        res = minimize(
            _obj_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": int(maxiter), "ftol": 1e-12, "gtol": 1e-8},
        )
        self.unpack_params(res.x)
        return res

    def predict_star(
        self,
        extractor: PhysicsInvariantExtractorNP,
        f_scale: np.ndarray,
        flux: np.ndarray,
        sig: np.ndarray,
        dq: np.ndarray,
        ec: np.ndarray,
        tpl: np.ndarray,
        *,
        clean_idx: tuple[int, ...] | list[int] = V9_MOE_CLEAN_IDX,
        cahk_s_index: np.ndarray | None = None,
        cahk_snr: np.ndarray | None = None,
        cahk_snr_ref: float = 50.0,
        cahk_snr_slope: float = 6.0,
        bjd: np.ndarray | None = None,
        fiber_upgrade_bjd: float | None = 2457170.0,
        min_fiber_segment_epochs: int = 8,
        eb_gain_tau: float | None = None,
        chunk_size: int = 32,
        n_workers: int = 1,
    ) -> np.ndarray:
        """Zero-shot RV prediction for one star (100% Doppler-gauge & ``v_sys`` invariant)."""
        extractor.set_template(tpl)
        idx_list = list(clean_idx)
        n_epochs = int(flux.shape[0])
        workers = (os.cpu_count() or 1) if n_workers < 0 else max(int(n_workers), 1)
        if workers > 1 and n_epochs > 1:
            # Pre-populate read-only template caches before parallel chunk extraction
            d0, d1, d2, d3 = extractor._compute_template_derivatives()
            length = int(flux.shape[-1])
            trim = min(extractor.edge_trim, length // 8)
            extractor._get_depth_bin_matrices(slice(trim, length - trim), d0, d1, d2, d3)
            eff_chunk = max(1, min(int(chunk_size), math.ceil(n_epochs / workers)))
            slices = [(i, min(i + eff_chunk, n_epochs)) for i in range(0, n_epochs, eff_chunk)]

            def _run_chunk(bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
                lo, hi = bounds
                v0_b, f_b = extractor.extract_physics_features(
                    flux[lo:hi], sig[lo:hi], dq[lo:hi], ec[lo:hi]
                )
                return v0_b, f_b[:, idx_list]

            with ThreadPoolExecutor(max_workers=min(workers, len(slices))) as pool:
                pairs = list(pool.map(_run_chunk, slices))
            v0_chunks = [p[0] for p in pairs]
            f_chunks = [p[1] for p in pairs]
        else:
            v0_chunks, f_chunks = [], []
            for i in range(0, n_epochs, int(chunk_size)):
                v0_b, f_b = extractor.extract_physics_features(
                    flux[i : i + chunk_size],
                    sig[i : i + chunk_size],
                    dq[i : i + chunk_size],
                    ec[i : i + chunk_size],
                )
                v0_chunks.append(v0_b)
                f_chunks.append(f_b[:, idx_list])
        v0_all = np.concatenate(v0_chunks, axis=0)
        f6 = np.concatenate(f_chunks, axis=0)

        use_split_center = False
        if bjd is not None and fiber_upgrade_bjd is not None:
            bjd_arr = np.asarray(bjd, dtype=np.float64).reshape(-1)
            if bjd_arr.size == f6.shape[0]:
                pre_np = bjd_arr < float(fiber_upgrade_bjd)
                n_pre = int(np.sum(pre_np))
                n_post = int(bjd_arr.size - n_pre)
                if n_pre >= int(min_fiber_segment_epochs) and n_post >= int(min_fiber_segment_epochs):
                    use_split_center = True
                    post_np = ~pre_np
                    f6_c = np.empty_like(f6)
                    f6_c[pre_np] = np.clip(f6[pre_np] - np.median(f6[pre_np], axis=0, keepdims=True), -10.0, 10.0)
                    f6_c[post_np] = np.clip(f6[post_np] - np.median(f6[post_np], axis=0, keepdims=True), -10.0, 10.0)
        if not use_split_center:
            med6 = np.median(f6, axis=0, keepdims=True)
            f6_c = np.clip(f6 - med6, -10.0, 10.0)

        if self.n_features == len(idx_list) + 1:
            cahk_rel = compute_relative_cahk(
                cahk_s_index,
                f6_c.shape[0],
                cahk_snr=cahk_snr,
                cahk_snr_ref=cahk_snr_ref,
                cahk_snr_slope=cahk_snr_slope,
            )
            f_in = np.concatenate([f6_c, cahk_rel[:, None]], axis=-1)
        else:
            f_in = f6_c

        z_val = float(np.clip((float(np.mean(1.0 - extractor.stellar_template)) - 0.12) / 0.05, -2.5, 2.5))
        z_arr = np.full((f_in.shape[0],), z_val, dtype=np.float64)
        snr_arr = np.clip(np.asarray(ec[:, 3], dtype=np.float64), 10.0, 600.0)
        scale = np.asarray(f_scale, dtype=np.float64).reshape(1, -1)
        dv_np = self.forward(f_in.astype(np.float64) / scale, z_arr, snr_arr)

        if eb_gain_tau is not None:
            gamma = fit_empirical_bayes_gain(
                v0_all,
                dv_np,
                bjd=bjd,
                tau=float(eb_gain_tau),
                fiber_upgrade_bjd=float(fiber_upgrade_bjd) if fiber_upgrade_bjd is not None else 2457170.0,
            )
            return v0_all - gamma * dv_np
        return v0_all - dv_np

    def to_dict(self, f_scale: np.ndarray | None = None, clean_idx: tuple[int, ...] = V9_MOE_CLEAN_IDX) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_type": "BoundedMoELinearRVNP",
            "n_features": self.n_features,
            "n_experts": self.n_experts,
            "teff_centers": self.teff_centers.tolist(),
            "teff_sigma": self.teff_sigma,
            "expert_weights": self.expert_weights.tolist(),
            "bias": self.bias.tolist(),
            "snr_slope_raw": float(self.snr_slope_raw),
            "snr_shift": float(self.snr_shift),
            "clean_idx": list(clean_idx),
        }
        if f_scale is not None:
            payload["f_scale"] = np.asarray(f_scale, dtype=np.float64).tolist()
        return payload

    def save_json(
        self,
        path: Path | str,
        *,
        f_scale: np.ndarray | None = None,
        clean_idx: tuple[int, ...] = V9_MOE_CLEAN_IDX,
    ) -> None:
        Path(path).write_text(json.dumps(self.to_dict(f_scale=f_scale, clean_idx=clean_idx), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> tuple["BoundedMoELinearRVNP", np.ndarray | None, tuple[int, ...]]:
        w = np.asarray(data["expert_weights"], dtype=np.float64)
        model = cls(n_features=int(w.shape[1]), n_experts=int(w.shape[0]))
        model.expert_weights = w.copy()
        model.bias = np.asarray(data["bias"], dtype=np.float64).reshape(1)
        model.snr_slope_raw = float(np.asarray(data["snr_slope_raw"]).reshape(-1)[0])
        model.snr_shift = float(np.asarray(data["snr_shift"]).reshape(-1)[0])
        if "teff_centers" in data:
            model.teff_centers = np.asarray(data["teff_centers"], dtype=np.float64).reshape(-1)
        if "teff_sigma" in data:
            model.teff_sigma = float(data["teff_sigma"])
        f_scale = np.asarray(data["f_scale"], dtype=np.float64) if "f_scale" in data else None
        clean_idx = tuple(int(i) for i in data.get("clean_idx", V9_MOE_CLEAN_IDX))
        return model, f_scale, clean_idx

    @classmethod
    def load_json(cls, path: Path | str) -> tuple["BoundedMoELinearRVNP", np.ndarray | None, tuple[int, ...]]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_torch_state_dict(cls, state_dict: dict[str, Any]) -> "BoundedMoELinearRVNP":
        """Construct from a PyTorch ``BoundedMoELinearRV.state_dict()`` (tensor or ndarray values)."""
        def _to_np(v: Any) -> np.ndarray:
            return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

        w = _to_np(state_dict["expert_weights"]).astype(np.float64)
        model = cls(n_features=int(w.shape[1]), n_experts=int(w.shape[0]))
        model.expert_weights = w.copy()
        model.bias = _to_np(state_dict["bias"]).astype(np.float64).reshape(1)
        model.snr_slope_raw = float(_to_np(state_dict["snr_slope_raw"]).reshape(-1)[0])
        model.snr_shift = float(_to_np(state_dict["snr_shift"]).reshape(-1)[0])
        if "teff_centers" in state_dict:
            model.teff_centers = _to_np(state_dict["teff_centers"]).astype(np.float64).reshape(-1)
        return model


class PRISMRVVisNIRModelNP:
    """Pure NumPy/SciPy 27-parameter Bounded-Gate Mixture of 3 Cool-Star Linear Experts."""

    def __init__(self, n_features: int = 8, n_experts: int = 3) -> None:
        self.n_features = int(n_features)
        self.n_experts = int(n_experts)
        self.cool_centers = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        self.cool_sigma = 0.75

        self.expert_weights = np.zeros((self.n_experts, self.n_features), dtype=np.float64)
        self.bias = np.zeros((1,), dtype=np.float64)
        self.snr_slope_raw = 0.5
        self.snr_shift = 0.0

    def gate_weights(
        self, z_cool: np.ndarray, snr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.asarray(z_cool, dtype=np.float64)
        s = np.asarray(snr, dtype=np.float64)
        logits = -0.5 * ((z[:, None] - self.cool_centers[None, :]) / self.cool_sigma) ** 2
        probs = _softmax(logits, axis=-1)
        slope = float(_softplus(self.snr_slope_raw))
        log_snr = np.log(np.maximum(s, 10.0) / 80.0)
        g_snr = _sigmoid(slope * (log_snr - self.snr_shift))[:, None]
        w_eff = g_snr * (probs @ self.expert_weights)
        return probs, g_snr, w_eff

    def forward(self, x_norm: np.ndarray, z_cool: np.ndarray, snr: np.ndarray) -> np.ndarray:
        _, _, w_eff = self.gate_weights(z_cool, snr)
        x_safe = np.clip(np.asarray(x_norm, dtype=np.float64), -5.0, 5.0)
        return np.sum(w_eff * x_safe, axis=-1) + self.bias[0]

    def __call__(self, x_norm: np.ndarray, z_cool: np.ndarray, snr: np.ndarray) -> np.ndarray:
        return self.forward(x_norm, z_cool, snr)

    @staticmethod
    def template_coolness_proxy(tpl: np.ndarray) -> float:
        mean_abs = float(np.mean(1.0 - np.asarray(tpl, dtype=np.float64)))
        return float(np.clip((mean_abs - 0.22) / 0.10, -2.5, 2.5))

    def predict_star(
        self,
        extractor: PhysicsInvariantExtractorNP,
        f_scale: np.ndarray,
        flux: np.ndarray,
        sig: np.ndarray,
        dq: np.ndarray,
        ec: np.ndarray,
        tpl: np.ndarray,
        *,
        clean_idx: tuple[int, ...] | list[int] = V9_MOE_CLEAN_IDX,
        halpha_index: np.ndarray | None = None,
        caii_irt_index: np.ndarray | None = None,
        rv_drift_m_s: np.ndarray | None = None,
        eb_gain_tau: float | None = None,
        chunk_size: int = 32,
        n_workers: int = 1,
    ) -> np.ndarray:
        """Zero-shot VIS/NIR RV prediction for one cool star."""
        extractor.set_template(tpl)
        idx_list = list(clean_idx)
        n_epochs = int(flux.shape[0])
        workers = (os.cpu_count() or 1) if n_workers < 0 else max(int(n_workers), 1)
        if workers > 1 and n_epochs > 1:
            d0, d1, d2, d3 = extractor._compute_template_derivatives()
            length = int(flux.shape[-1])
            trim = min(extractor.edge_trim, length // 8)
            extractor._get_depth_bin_matrices(slice(trim, length - trim), d0, d1, d2, d3)
            eff_chunk = max(1, min(int(chunk_size), math.ceil(n_epochs / workers)))
            slices = [(i, min(i + eff_chunk, n_epochs)) for i in range(0, n_epochs, eff_chunk)]

            def _run_chunk(bounds: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
                lo, hi = bounds
                v0_b, f_b = extractor.extract_physics_features(
                    flux[lo:hi], sig[lo:hi], dq[lo:hi], ec[lo:hi]
                )
                return v0_b, f_b[:, idx_list]

            with ThreadPoolExecutor(max_workers=min(workers, len(slices))) as pool:
                pairs = list(pool.map(_run_chunk, slices))
            v0_chunks = [p[0] for p in pairs]
            f_chunks = [p[1] for p in pairs]
        else:
            v0_chunks, f_chunks = [], []
            for i in range(0, n_epochs, int(chunk_size)):
                v0_b, f_b = extractor.extract_physics_features(
                    flux[i : i + chunk_size],
                    sig[i : i + chunk_size],
                    dq[i : i + chunk_size],
                    ec[i : i + chunk_size],
                )
                v0_chunks.append(v0_b)
                f_chunks.append(f_b[:, idx_list])
        v0_all = np.concatenate(v0_chunks, axis=0)
        f6 = np.concatenate(f_chunks, axis=0)
        f6_c = np.clip(f6 - np.median(f6, axis=0, keepdims=True), -10.0, 10.0)

        n_ep = f6_c.shape[0]
        ha_rel = compute_relative_index(halpha_index, n_ep)
        irt_rel = compute_relative_index(caii_irt_index, n_ep)
        chrom = np.stack([ha_rel, irt_rel], axis=-1)
        f_in = np.concatenate([f6_c, chrom], axis=-1) if self.n_features == len(idx_list) + 2 else f6_c

        z_val = self.template_coolness_proxy(extractor.stellar_template)
        z_arr = np.full((n_ep,), z_val, dtype=np.float64)
        snr_arr = np.clip(np.asarray(ec[:, 3], dtype=np.float64), 10.0, 400.0)
        scale = np.asarray(f_scale, dtype=np.float64).reshape(1, -1)
        dv_np = self.forward(f_in.astype(np.float64) / scale, z_arr, snr_arr)

        if rv_drift_m_s is not None:
            drift = np.asarray(rv_drift_m_s, dtype=np.float64).reshape(-1)
            if drift.size == v0_all.size:
                v0_all = v0_all - np.where(np.isfinite(drift), drift, 0.0)

        if eb_gain_tau is not None:
            gamma = fit_empirical_bayes_gain(v0_all, dv_np, tau=float(eb_gain_tau))
            return v0_all - gamma * dv_np
        return v0_all - dv_np

    def to_dict(
        self,
        f_scale: np.ndarray | None = None,
        clean_idx: tuple[int, ...] = V9_MOE_CLEAN_IDX,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_type": "PRISMRVVisNIRModelNP",
            "n_features": self.n_features,
            "n_experts": self.n_experts,
            "cool_centers": self.cool_centers.tolist(),
            "cool_sigma": self.cool_sigma,
            "expert_weights": self.expert_weights.tolist(),
            "bias": self.bias.tolist(),
            "snr_slope_raw": float(self.snr_slope_raw),
            "snr_shift": float(self.snr_shift),
            "clean_idx": list(clean_idx),
            "feature_names": list(VISNIR_FEATURE_NAMES),
            "instrument": "CARMENES_VISNIR",
        }
        if f_scale is not None:
            payload["f_scale"] = np.asarray(f_scale, dtype=np.float64).tolist()
        return payload

    def save_json(
        self,
        path: Path | str,
        *,
        f_scale: np.ndarray | None = None,
        clean_idx: tuple[int, ...] = V9_MOE_CLEAN_IDX,
    ) -> None:
        Path(path).write_text(json.dumps(self.to_dict(f_scale=f_scale, clean_idx=clean_idx), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> tuple["PRISMRVVisNIRModelNP", np.ndarray | None, tuple[int, ...]]:
        w = np.asarray(data["expert_weights"], dtype=np.float64)
        model = cls(n_features=int(w.shape[1]), n_experts=int(w.shape[0]))
        model.expert_weights = w.copy()
        model.bias = np.asarray(data["bias"], dtype=np.float64).reshape(1)
        model.snr_slope_raw = float(np.asarray(data["snr_slope_raw"]).reshape(-1)[0])
        model.snr_shift = float(np.asarray(data["snr_shift"]).reshape(-1)[0])
        if "cool_centers" in data:
            model.cool_centers = np.asarray(data["cool_centers"], dtype=np.float64).reshape(-1)
        if "cool_sigma" in data:
            model.cool_sigma = float(data["cool_sigma"])
        f_scale = np.asarray(data["f_scale"], dtype=np.float64) if "f_scale" in data else None
        clean_idx = tuple(int(i) for i in data.get("clean_idx", V9_MOE_CLEAN_IDX))
        return model, f_scale, clean_idx

    @classmethod
    def load_json(cls, path: Path | str) -> tuple["PRISMRVVisNIRModelNP", np.ndarray | None, tuple[int, ...]]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_torch_state_dict(cls, state_dict: dict[str, Any]) -> "PRISMRVVisNIRModelNP":
        def _to_np(v: Any) -> np.ndarray:
            return v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)

        w = _to_np(state_dict["expert_weights"]).astype(np.float64)
        model = cls(n_features=int(w.shape[1]), n_experts=int(w.shape[0]))
        model.expert_weights = w.copy()
        model.bias = _to_np(state_dict["bias"]).astype(np.float64).reshape(1)
        model.snr_slope_raw = float(_to_np(state_dict["snr_slope_raw"]).reshape(-1)[0])
        model.snr_shift = float(_to_np(state_dict["snr_shift"]).reshape(-1)[0])
        if "cool_centers" in state_dict:
            model.cool_centers = _to_np(state_dict["cool_centers"]).astype(np.float64).reshape(-1)
        return model
