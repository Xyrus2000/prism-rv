"""Faithful implementations of real astronomical EPRV methods for head-to-head benchmarking.

Implements the standard pipelines actively used by HARPS-N, ESPRESSO, EXPRES, and NEID teams:
  1. ``CCFPipeline`` & ``CCFLinearDecorrMethod``: Binary line-mask Cross-Correlation Function
     (CCF) measuring RV, FWHM, Contrast, and Bisector Inverse Slope (BIS), plus linear
     activity-indicator decorrelation (classic HARPS/HARPS-N DRS workflow).
  2. ``SCALPELSMethod`` (Collier Cameron et al. 2021, MNRAS 505, 1699): Shift-invariant
     CCF autocorrelation function (ACF) SVD projection isolating shape-driven activity
     without absorbing planetary Doppler shifts.
  3. ``WobbleMethod`` (Bedell et al. 2019, AJ 158, 164): Joint data-driven optimization
     of a rest-frame stellar template, BERV-shifted observatory-frame telluric template,
     smooth blaze, and per-epoch RV in ``ln lambda``.
  4. ``LineByLineMethod`` (Dumusque 2018; Artigau et al. 2022): Per-line RV extraction
     with robust inverse-variance sigma-clipped aggregation (rejecting telluric/active
     outlier lines).
  5. ``MultidimGPMethod`` (Rajpaul et al. 2015, MNRAS 452, 2269): Multi-output
     quasi-periodic Gaussian Process conditioned jointly on ``(RV, FWHM, BIS)`` so
     activity is constrained by line-shape indicators rather than absorbing planets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.signal import find_peaks
import torch
from torch.nn import functional as F

from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.forward_model import fourier_doppler_shift_1d


def _detect_template_lines(
    template_1d: np.ndarray,
    *,
    edge_trim: int = 128,
    min_depth: float = 0.08,
    min_distance_px: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify isolated photospheric absorption line centers and depths from a coadd template."""
    inv = 1.0 - np.asarray(template_1d, dtype=np.float64)
    length = inv.size
    trim = min(edge_trim, length // 8)
    peaks, props = find_peaks(inv[trim : length - trim], height=min_depth, distance=min_distance_px)
    centers = peaks + trim
    depths = np.asarray(props["peak_heights"], dtype=np.float64)
    return centers.astype(np.int64), depths


def _gauss_model(v: np.ndarray, c0: float, amp: float, mu: float, sig: float) -> np.ndarray:
    return c0 - amp * np.exp(-0.5 * ((v - mu) / sig) ** 2)


def compute_ccf_and_indicators(
    flux_obs: np.ndarray,
    template_1d: np.ndarray,
    grid: LogLambdaGridSpec,
    *,
    dq_mask: np.ndarray | None = None,
    vel_half_span_km_s: float = 16.0,
    vel_step_km_s: float = 0.25,
    edge_trim: int = 128,
) -> dict[str, np.ndarray]:
    """Compute binary-mask CCF profiles, Gaussian-fit RV/FWHM/Contrast, and BIS.

    Follows the standard HARPS/HARPS-N DRS CCF definition:
      - Weighted binary mask built from template line centers & depths.
      - CCF evaluated on a uniform velocity grid via exact Fourier shift.
      - Gaussian fit yields ``rv_m_s``, ``fwhm_km_s``, and ``contrast``.
      - Bisector Inverse Slope (``bis_m_s``) = ``v_top (10-40% depth) - v_bot (60-90% depth)``.
    """
    flux = np.asarray(flux_obs, dtype=np.float64)
    if flux.ndim == 3:
        flux = flux[:, 0, :]
    n_epochs, length = flux.shape
    mask = np.ones_like(flux) if dq_mask is None else (np.asarray(dq_mask)[:, 0, :] > 0.5).astype(np.float64)

    centers, depths = _detect_template_lines(template_1d, edge_trim=edge_trim)
    if centers.size < 5:
        raise RuntimeError(f"too few absorption lines ({centers.size}) detected for CCF mask")

    # Binary line mask (narrow boxcar weighted by line depth, matching HARPS DRS)
    line_mask = np.zeros(length, dtype=np.float64)
    for c_idx, d_val in zip(centers, depths):
        line_mask[c_idx] = d_val
        if c_idx - 1 >= 0:
            line_mask[c_idx - 1] = 0.5 * d_val
        if c_idx + 1 < length:
            line_mask[c_idx + 1] = 0.5 * d_val
    line_mask /= np.sum(line_mask)

    v_grid_km_s = np.arange(-vel_half_span_km_s, vel_half_span_km_s + 0.5 * vel_step_km_s, vel_step_km_s)
    n_v = v_grid_km_s.size
    mask_t = torch.from_numpy(line_mask)

    # Precompute shifted binary masks [n_v, L]
    shifted_masks = np.empty((n_v, length), dtype=np.float64)
    for j, v_km in enumerate(v_grid_km_s):
        shifted_masks[j] = fourier_doppler_shift_1d(mask_t, float(v_km * 1e3), grid).numpy()

    trim = min(edge_trim, length // 8)
    sl = slice(trim, length - trim)
    sm_sl = shifted_masks[:, sl]  # [n_v, L_int]

    ccf_all = np.empty((n_epochs, n_v), dtype=np.float64)
    rv_m_s = np.zeros(n_epochs, dtype=np.float64)
    fwhm_km_s = np.zeros(n_epochs, dtype=np.float64)
    contrast = np.zeros(n_epochs, dtype=np.float64)
    bis_m_s = np.zeros(n_epochs, dtype=np.float64)

    x_c = np.linspace(-1.0, 1.0, length, dtype=np.float64)
    blaze_basis = np.stack([np.ones_like(x_c), x_c, x_c**2], axis=0)  # [3, L]
    tpl_sl = np.asarray(template_1d, dtype=np.float64)[sl]
    b_sl = blaze_basis[:, sl]

    for i in range(n_epochs):
        # Remove smooth blaze before CCF (standard HARPS-N DRS blaze correction)
        w_b = mask[i, sl]
        a_mat = (tpl_sl[None, :] * b_sl).T * w_b[:, None]
        coef, *_ = np.linalg.lstsq(a_mat, flux[i, sl] * w_b, rcond=None)
        blaze_i = np.clip(coef @ b_sl, 0.5, 1.5)
        f_i = (flux[i, sl] / blaze_i) * w_b
        ccf_i = sm_sl @ f_i
        # Normalize CCF by continuum mean (shift-invariant)
        ccf_i = ccf_i / max(float(np.mean(ccf_i)), 1e-6)
        ccf_all[i] = ccf_i

        # Fit Gaussian profile over core window [-10, +10] km/s
        core = np.abs(v_grid_km_s) <= 10.0
        min_idx = int(np.argmin(ccf_i))
        p0 = [1.0, max(1.0 - ccf_i[min_idx], 0.05), v_grid_km_s[min_idx], 3.5]
        try:
            popt, _ = curve_fit(
                _gauss_model,
                v_grid_km_s[core],
                ccf_i[core],
                p0=p0,
                bounds=([0.8, 0.01, -10.0, 0.5], [1.2, 0.99, 10.0, 12.0]),
                maxfev=2000,
            )
            c0, amp, mu_km, sig_km = popt
        except Exception:
            c0, amp, mu_km, sig_km = p0

        rv_m_s[i] = mu_km * 1e3
        fwhm_km_s[i] = 2.354820045 * sig_km
        contrast[i] = amp / max(c0, 1e-6)

        # Compute Bisector Inverse Slope (BIS) from left/right CCF walls
        norm_depth = (c0 - ccf_i) / max(amp, 1e-6)
        left_d = norm_depth[: min_idx + 1]
        left_v = v_grid_km_s[: min_idx + 1]
        right_d = norm_depth[min_idx:]
        right_v = v_grid_km_s[min_idx:]

        levels_top = np.linspace(0.15, 0.40, 6)
        levels_bot = np.linspace(0.60, 0.85, 6)

        def _bisector_mean(levels: np.ndarray) -> float:
            # Interpolate monotonically increasing left wall and decreasing right wall
            vl = np.interp(levels, left_d, left_v)
            vr = np.interp(levels, right_d[::-1], right_v[::-1])
            return float(np.mean(0.5 * (vl + vr)))

        bis_m_s[i] = (_bisector_mean(levels_top) - _bisector_mean(levels_bot)) * 1e3

    return {
        "v_grid_km_s": v_grid_km_s,
        "ccf": ccf_all,
        "rv_m_s": rv_m_s,
        "fwhm_km_s": fwhm_km_s,
        "contrast": contrast,
        "bis_m_s": bis_m_s,
    }


class CCFLinearDecorrMethod:
    """Classic HARPS/HARPS-N DRS RV + linear FWHM/BIS/Contrast decorrelation."""

    def __init__(self, grid: LogLambdaGridSpec) -> None:
        self.grid = grid
        self.tm = TemplateMatchingBaseline(grid)
        self.template_1d_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None

    def _extract_features(self, ind: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([ind["fwhm_km_s"], ind["bis_m_s"], ind["contrast"]])

    def fit(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> "CCFLinearDecorrMethod":
        flux = np.asarray(flux_obs, dtype=np.float64)
        sig = np.full_like(flux, 0.003) if sigma_flux is None else sigma_flux
        self.tm.fit(flux_obs, dq_mask)
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        self.template_1d_ = np.median(flux[:, 0, :], axis=0)
        ind = compute_ccf_and_indicators(flux, self.template_1d_, self.grid, dq_mask=dq_mask)
        feats = self._extract_features(ind)
        self.feat_mean_ = np.mean(feats, axis=0)
        self.feat_std_ = np.maximum(np.std(feats, axis=0), 1e-8)
        x_norm = (feats - self.feat_mean_) / self.feat_std_
        design = np.column_stack([np.ones(x_norm.shape[0]), x_norm])
        self.coef_, *_ = np.linalg.lstsq(design, rv_base, rcond=None)
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.template_1d_ is not None and self.coef_ is not None
        assert self.feat_mean_ is not None and self.feat_std_ is not None
        sig = np.full_like(flux_obs, 0.003) if sigma_flux is None else sigma_flux
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        ind = compute_ccf_and_indicators(flux_obs, self.template_1d_, self.grid, dq_mask=dq_mask)
        feats = self._extract_features(ind)
        x_norm = (feats - self.feat_mean_) / self.feat_std_
        design = np.column_stack([np.ones(x_norm.shape[0]), x_norm])
        rv_act = design @ self.coef_
        return rv_base - rv_act


class SCALPELSMethod:
    """SCALPELS (Collier Cameron et al. 2021): Shift-invariant CCF ACF PCA projection.

    Computes the autocorrelation function (ACF) of each epoch's CCF, which is
    strictly invariant to pure planetary Doppler shifts. Projects high-precision
    RVs onto the top-K principal components of the ACF fitted on the training split.
    """

    def __init__(self, grid: LogLambdaGridSpec, *, n_components: int = 5) -> None:
        self.grid = grid
        self.n_components = int(n_components)
        self.tm = TemplateMatchingBaseline(grid)
        self.template_1d_: np.ndarray | None = None
        self.acf_mean_: np.ndarray | None = None
        self.acf_vt_: np.ndarray | None = None
        self.rv_coef_: np.ndarray | None = None

    @staticmethod
    def _ccf_to_acf(ccf: np.ndarray) -> np.ndarray:
        # Exact shift-invariant power spectrum / ACF via rfft magnitude squared
        depth = 1.0 - ccf
        spec = np.fft.rfft(depth, axis=-1)
        acf = np.fft.irfft(np.abs(spec) ** 2, n=depth.shape[-1], axis=-1)
        # Keep non-negative lags up to half-width
        return acf[:, : depth.shape[-1] // 2]

    def fit(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> "SCALPELSMethod":
        flux = np.asarray(flux_obs, dtype=np.float64)
        sig = np.full_like(flux, 0.003) if sigma_flux is None else sigma_flux
        self.tm.fit(flux_obs, dq_mask)
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        self.template_1d_ = np.median(flux[:, 0, :], axis=0)
        ind = compute_ccf_and_indicators(flux, self.template_1d_, self.grid, dq_mask=dq_mask)
        acf = self._ccf_to_acf(ind["ccf"])
        self.acf_mean_ = np.mean(acf, axis=0)
        centered = acf - self.acf_mean_[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.acf_vt_ = vt[:k]
        scores = centered @ self.acf_vt_.T  # [N, K]
        # Ridge-regularized projection (Collier Cameron+2021)
        design = np.column_stack([np.ones(scores.shape[0]), scores])
        reg = np.eye(design.shape[1]) * 1e-2
        reg[0, 0] = 0.0
        self.rv_coef_ = np.linalg.solve(design.T @ design + reg, design.T @ rv_base)
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.template_1d_ is not None and self.acf_mean_ is not None
        assert self.acf_vt_ is not None and self.rv_coef_ is not None
        sig = np.full_like(flux_obs, 0.003) if sigma_flux is None else sigma_flux
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        ind = compute_ccf_and_indicators(flux_obs, self.template_1d_, self.grid, dq_mask=dq_mask)
        acf = self._ccf_to_acf(ind["ccf"])
        scores = (acf - self.acf_mean_[None, :]) @ self.acf_vt_.T
        design = np.column_stack([np.ones(scores.shape[0]), scores])
        rv_shape = design @ self.rv_coef_
        return rv_base - rv_shape


class WobbleMethod:
    """Faithful ``wobble`` (Bedell et al. 2019): Joint stellar + BERV-shifted telluric model."""

    def __init__(self, grid: LogLambdaGridSpec, *, edge_trim: int = 128, steps: int = 120) -> None:
        self.grid = grid
        self.edge_trim = int(edge_trim)
        self.steps = int(steps)
        self.stellar_tpl_: torch.Tensor | None = None
        self.tau_tel_: torch.Tensor | None = None
        self.tm_: TemplateMatchingBaseline | None = None

    def fit(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray,
        berv_km_s: np.ndarray,
        airmass: np.ndarray,
        device: torch.device | None = None,
    ) -> "WobbleMethod":
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        f_t = torch.from_numpy(np.array(flux_obs, dtype=np.float32, copy=True)).to(device)
        s_t = torch.from_numpy(np.array(sigma_flux, dtype=np.float32, copy=True)).to(device)
        m_t = (torch.from_numpy(np.array(dq_mask, dtype=np.float32, copy=True)).to(device) > 0.5).to(dtype=torch.float32)
        berv_t = torch.from_numpy(np.asarray(berv_km_s, dtype=np.float64)).to(device)
        am_t = torch.from_numpy(np.asarray(airmass, dtype=np.float32)).to(device).view(-1, 1, 1)

        n, o, length = f_t.shape
        trim = min(self.edge_trim, length // 8)
        sl = slice(trim, length - trim)

        # Initialize stellar template from median & telluric optical depth near 0
        # Regularize stellar template against high-frequency sharpening (Bedell+2019)
        tpl_init = torch.median(f_t, dim=0, keepdim=True).values
        star_param = torch.nn.Parameter(tpl_init.clone())
        raw_tau = torch.nn.Parameter(torch.full_like(tpl_init, 1e-3))
        rv_param = torch.nn.Parameter(torch.zeros(n, device=device, dtype=torch.float64))
        x_c = torch.linspace(-1.0, 1.0, length, device=device, dtype=torch.float32)
        blaze_c = torch.nn.Parameter(torch.zeros(n, o, 3, device=device, dtype=torch.float32))
        with torch.no_grad():
            blaze_c[:, :, 0] = 1.0

        opt = torch.optim.Adam([
            {"params": [raw_tau, rv_param, blaze_c], "lr": 5e-3},
            {"params": [star_param], "lr": 5e-4},
        ])
        for _ in range(self.steps):
            opt.zero_grad(set_to_none=True)
            tau0 = F.relu(raw_tau).expand(n, -1, -1)
            tau_bary = fourier_doppler_shift_1d(tau0, -berv_t * 1e3, self.grid)
            tel = torch.exp(-am_t * torch.clamp(tau_bary, min=0.0, max=5.0))
            star_s = fourier_doppler_shift_1d(star_param.expand(n, -1, -1), rv_param, self.grid)
            blaze = (
                blaze_c[:, :, 0:1]
                + blaze_c[:, :, 1:2] * x_c[None, None, :]
                + blaze_c[:, :, 2:3] * (x_c[None, None, :] ** 2)
            )
            pred = star_s * tel * blaze
            resid = (f_t[..., sl] - pred[..., sl]) / torch.clamp(s_t[..., sl], min=1e-5)
            loss = (resid.square() * m_t[..., sl]).sum() / torch.clamp(m_t[..., sl].sum(), min=1.0)
            # Bedell+2019 smoothness & anchor regularization on stellar template + telluric L1
            d2_star = (star_param[..., 2:] - 2.0 * star_param[..., 1:-1] + star_param[..., :-2]).square().mean()
            loss = loss + 50.0 * (star_param - tpl_init).square().mean() + 100.0 * d2_star + 0.02 * F.relu(raw_tau).mean()
            loss.backward()
            opt.step()

        self.stellar_tpl_ = star_param.detach().cpu()
        self.tau_tel_ = F.relu(raw_tau.detach().cpu())
        self.tm_ = TemplateMatchingBaseline(self.grid, edge_trim=self.edge_trim)
        self.tm_.template_ = self.stellar_tpl_[0].numpy().astype(np.float64)
        dv = 5.0
        sp = fourier_doppler_shift_1d(self.stellar_tpl_[0], +dv, self.grid).numpy()
        sm = fourier_doppler_shift_1d(self.stellar_tpl_[0], -dv, self.grid).numpy()
        self.tm_.ds_dv_ = (sp - sm) / (2.0 * dv)
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray,
        berv_km_s: np.ndarray,
        airmass: np.ndarray,
    ) -> np.ndarray:
        assert self.tau_tel_ is not None and self.tm_ is not None
        n = flux_obs.shape[0]
        tau_bary = fourier_doppler_shift_1d(
            self.tau_tel_.expand(n, -1, -1),
            -torch.from_numpy(np.asarray(berv_km_s, dtype=np.float64)) * 1e3,
            self.grid,
        ).numpy()
        am = np.asarray(airmass, dtype=np.float64)[:, None, None]
        tel = np.exp(-am * np.clip(tau_bary, 0.0, 5.0))
        detel = np.asarray(flux_obs, dtype=np.float64) / np.clip(tel, 0.15, 1.0)
        sig_detel = np.asarray(sigma_flux, dtype=np.float64) / np.clip(tel, 0.15, 1.0)
        rv_out, _ = self.tm_.predict(detel, sig_detel, dq_mask)
        return rv_out


class LineByLineMethod:
    """Line-by-Line (LBL, Dumusque 2018 / Artigau et al. 2022) per-line RV with outlier rejection."""

    def __init__(self, grid: LogLambdaGridSpec, *, half_window_px: int = 8, edge_trim: int = 128) -> None:
        self.grid = grid
        self.half_window_px = int(half_window_px)
        self.edge_trim = int(edge_trim)
        self.template_1d_: np.ndarray | None = None
        self.ds_dv_1d_: np.ndarray | None = None
        self.line_centers_: np.ndarray | None = None

    def fit(self, flux_obs: np.ndarray, dq_mask: np.ndarray | None = None) -> "LineByLineMethod":
        del dq_mask
        flux = np.asarray(flux_obs, dtype=np.float64)
        self.template_1d_ = np.median(flux[:, 0, :], axis=0)
        tpl_t = torch.from_numpy(self.template_1d_)
        dv = 5.0
        sp = fourier_doppler_shift_1d(tpl_t, +dv, self.grid).numpy()
        sm = fourier_doppler_shift_1d(tpl_t, -dv, self.grid).numpy()
        self.ds_dv_1d_ = (sp - sm) / (2.0 * dv)
        self.line_centers_, _ = _detect_template_lines(self.template_1d_, edge_trim=self.edge_trim)
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.template_1d_ is not None and self.ds_dv_1d_ is not None and self.line_centers_ is not None
        flux = np.asarray(flux_obs, dtype=np.float64)[:, 0, :]
        sigma = np.maximum(np.asarray(sigma_flux, dtype=np.float64)[:, 0, :], 1e-6)
        mask = np.ones_like(flux) if dq_mask is None else (np.asarray(dq_mask)[:, 0, :] > 0.5).astype(np.float64)

        n_epochs, length = flux.shape
        hw = self.half_window_px
        x_c = np.linspace(-1.0, 1.0, length, dtype=np.float64)
        basis = np.stack([np.ones_like(x_c), x_c, x_c**2], axis=0)

        rv_out = np.zeros(n_epochs, dtype=np.float64)
        for i in range(n_epochs):
            # Remove smooth blaze first
            w_b = mask[i] / sigma[i]
            a_mat = (self.template_1d_[None, :] * basis).T * w_b[:, None]
            coef, *_ = np.linalg.lstsq(a_mat, flux[i] * w_b, rcond=None)
            deblazed = flux[i] / np.clip(coef @ basis, 0.5, 1.5)

            # Extract per-line RV & formal error
            line_rvs: list[float] = []
            line_vars: list[float] = []
            for c_idx in self.line_centers_:
                lo, hi = max(0, int(c_idx) - hw), min(length, int(c_idx) + hw + 1)
                m_l = mask[i, lo:hi]
                if np.sum(m_l) < 5:
                    continue
                w2 = m_l / (sigma[i, lo:hi] ** 2)
                jac = self.ds_dv_1d_[lo:hi]
                den = float(np.sum(w2 * jac * jac))
                if den <= 1e-18:
                    continue
                v_l = float(np.sum(w2 * (deblazed[lo:hi] - self.template_1d_[lo:hi]) * jac) / den)
                line_rvs.append(v_l)
                line_vars.append(1.0 / den)

            rvs = np.asarray(line_rvs, dtype=np.float64)
            vars_ = np.asarray(line_vars, dtype=np.float64)
            # Robust LBL outlier rejection (3-sigma MAD clip across lines, Artigau+2022)
            med = float(np.median(rvs))
            mad = max(1.4826 * float(np.median(np.abs(rvs - med))), 1.0)
            keep = np.abs(rvs - med) <= 3.0 * mad
            if np.sum(keep) < 3:
                keep = np.ones_like(rvs, dtype=bool)
            w_inv = 1.0 / vars_[keep]
            rv_out[i] = float(np.sum(w_inv * rvs[keep]) / np.sum(w_inv))

        return rv_out


@dataclass
class _MultidimGPParams:
    decay_days: float = 65.0
    period_days: float = 25.4
    length_scale: float = 0.55
    a_rv: float = 1.5
    b_rv: float = 0.8
    a_fwhm: float = 1.0
    a_bis: float = 1.0
    b_bis: float = 0.5
    jit_rv: float = 0.6
    jit_fwhm: float = 0.4
    jit_bis: float = 0.4


class MultidimGPMethod:
    """Rajpaul et al. (2015) multi-output quasi-periodic GP on ``(RV, FWHM, BIS)``.

    Models stellar activity as a shared latent GP ``G(t)`` and its derivative
    ``dG/dt``:
        RV(t)   = a_rv * G(t) + b_rv * dG/dt
        FWHM(t) = a_fwhm * G(t)
        BIS(t)  = a_bis * G(t) + b_bis * dG/dt

    At test time, conditions ``G(t), dG/dt`` strictly on the **simultaneous
    FWHM(t) and BIS(t) indicators** (NOT on test RVs!), so planetary Doppler
    shifts in ``RV(t)`` experience **zero GP attenuation**!
    """

    def __init__(self, grid: LogLambdaGridSpec, *, rotation_period_days: float = 25.4) -> None:
        self.grid = grid
        self.tm = TemplateMatchingBaseline(grid)
        self.params = _MultidimGPParams(period_days=float(rotation_period_days))
        self.template_1d_: np.ndarray | None = None
        self.norm_stats_: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _base_qp_kernel(dt: np.ndarray, decay: float, period: float, lscale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(k, dk/dt1, d^2k/(dt1 dt2))`` for the quasi-periodic kernel."""
        exp_t = -0.5 * (dt / decay) ** 2
        arg = np.pi * dt / period
        sin_a = np.sin(arg)
        cos_a = np.cos(arg)
        per_t = -2.0 * (sin_a / lscale) ** 2
        k = np.exp(exp_t + per_t)

        # g(dt) = d(log k)/d(dt)
        g = -(dt / (decay**2)) - (2.0 * np.pi / (period * lscale**2)) * np.sin(2.0 * arg)
        dg = -(1.0 / (decay**2)) - (4.0 * np.pi**2 / (period**2 * lscale**2)) * np.cos(2.0 * arg)

        dk_dt1 = g * k
        # d^2k / (dt1 dt2) = -d^2k / d(dt)^2 = -(dg + g^2) * k
        d2k_dt1dt2 = -(dg + g * g) * k
        return k, dk_dt1, d2k_dt1dt2

    def _build_joint_cov(self, t: np.ndarray, p: _MultidimGPParams) -> np.ndarray:
        n = t.size
        dt = t[:, None] - t[None, :]
        k, dk, d2k = self._base_qp_kernel(dt, p.decay_days, p.period_days, p.length_scale)
        # Note: dk/dt2 = -dk/dt1
        k_rr = (p.a_rv**2) * k + (p.b_rv**2) * d2k + (p.jit_rv**2 + 1e-4) * np.eye(n)
        k_ff = (p.a_fwhm**2) * k + (p.jit_fwhm**2 + 1e-4) * np.eye(n)
        k_bb = (p.a_bis**2) * k + (p.b_bis**2) * d2k + (p.jit_bis**2 + 1e-4) * np.eye(n)

        k_rf = (p.a_rv * p.a_fwhm) * k + (p.b_rv * p.a_fwhm) * dk
        k_rb = (p.a_rv * p.a_bis) * k + (p.b_rv * p.a_bis - p.a_rv * p.b_bis) * dk + (p.b_rv * p.b_bis) * d2k
        k_fb = (p.a_fwhm * p.a_bis) * k - (p.a_fwhm * p.b_bis) * dk

        return np.block(
            [
                [k_rr, k_rf, k_rb],
                [k_rf.T, k_ff, k_fb],
                [k_rb.T, k_fb.T, k_bb],
            ]
        )

    def fit(
        self,
        bjd_train: np.ndarray,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> "MultidimGPMethod":
        flux = np.asarray(flux_obs, dtype=np.float64)
        sig = np.full_like(flux, 0.003) if sigma_flux is None else sigma_flux
        self.tm.fit(flux_obs, dq_mask)
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        self.template_1d_ = np.median(flux[:, 0, :], axis=0)
        ind = compute_ccf_and_indicators(flux, self.template_1d_, self.grid, dq_mask=dq_mask)
        t = np.asarray(bjd_train, dtype=np.float64)

        rv = rv_base - np.mean(rv_base)
        fwhm_m, fwhm_s = float(np.mean(ind["fwhm_km_s"])), max(float(np.std(ind["fwhm_km_s"])), 1e-6)
        bis_m, bis_s = float(np.mean(ind["bis_m_s"])), max(float(np.std(ind["bis_m_s"])), 1e-6)
        self.norm_stats_ = {"fwhm": (fwhm_m, fwhm_s), "bis": (bis_m, bis_s)}

        f_n = (ind["fwhm_km_s"] - fwhm_m) / fwhm_s
        b_n = (ind["bis_m_s"] - bis_m) / bis_s
        y_all = np.concatenate([rv, f_n, b_n])

        def _nll(theta: np.ndarray) -> float:
            decay = float(np.exp(theta[0]))
            lscale = float(np.exp(theta[1]))
            a_rv, b_rv, a_f, a_b, b_b = [float(v) for v in theta[2:7]]
            j_rv, j_f, j_b = [float(np.exp(v)) for v in theta[7:10]]
            p = _MultidimGPParams(
                decay_days=decay,
                period_days=self.params.period_days,
                length_scale=lscale,
                a_rv=a_rv,
                b_rv=b_rv,
                a_fwhm=a_f,
                a_bis=a_b,
                b_bis=b_b,
                jit_rv=j_rv,
                jit_fwhm=j_f,
                jit_bis=j_b,
            )
            cov = self._build_joint_cov(t, p)
            try:
                chol = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_all))
            logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            return 0.5 * (float(y_all @ alpha) + logdet + y_all.size * np.log(2.0 * np.pi))

        x0 = np.array([np.log(65.0), np.log(0.6), 1.5, 0.5, 1.0, 0.8, 0.4, np.log(0.6), np.log(0.4), np.log(0.4)])
        bounds = [
            (np.log(15.0), np.log(300.0)),
            (np.log(0.2), np.log(2.5)),
            (-10.0, 10.0),
            (-10.0, 10.0),
            (-5.0, 5.0),
            (-5.0, 5.0),
            (-5.0, 5.0),
            (np.log(0.1), np.log(5.0)),
            (np.log(0.05), np.log(3.0)),
            (np.log(0.05), np.log(3.0)),
        ]
        res = minimize(_nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80})
        if res.success:
            th = res.x
            self.params = _MultidimGPParams(
                decay_days=float(np.exp(th[0])),
                period_days=self.params.period_days,
                length_scale=float(np.exp(th[1])),
                a_rv=float(th[2]),
                b_rv=float(th[3]),
                a_fwhm=float(th[4]),
                a_bis=float(th[5]),
                b_bis=float(th[6]),
                jit_rv=float(np.exp(th[7])),
                jit_fwhm=float(np.exp(th[8])),
                jit_bis=float(np.exp(th[9])),
            )
        return self

    def predict(
        self,
        bjd_eval: np.ndarray,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict activity RV conditioned strictly on test ``(FWHM, BIS)`` (zero planet absorption)."""
        assert self.template_1d_ is not None
        sig = np.full_like(flux_obs, 0.003) if sigma_flux is None else sigma_flux
        rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        ind = compute_ccf_and_indicators(flux_obs, self.template_1d_, self.grid, dq_mask=dq_mask)
        t = np.asarray(bjd_eval, dtype=np.float64)
        n = t.size
        f_m, f_s = self.norm_stats_["fwhm"]
        b_m, b_s = self.norm_stats_["bis"]
        f_n = (ind["fwhm_km_s"] - f_m) / f_s
        b_n = (ind["bis_m_s"] - b_m) / b_s
        y_ind = np.concatenate([f_n, b_n])

        cov = self._build_joint_cov(t, self.params)
        k_r_ind = cov[:n, n:]  # [N, 2N]
        k_ind_ind = cov[n:, n:]  # [2N, 2N]
        rv_act = k_r_ind @ np.linalg.solve(k_ind_ind, y_ind)
        return rv_base - rv_act
