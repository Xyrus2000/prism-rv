"""Faithful multi-order implementations of traditional published EPRV algorithms.

Ported and upgraded for multi-order (15-order) real HARPS / HARPS-N / ESPRESSO spectra:
  1. ``CCFLinearDecorrMethod``: Multi-order binary-mask CCF (RV, FWHM, Contrast, BIS)
     + Ridge linear activity-indicator decorrelation (classic HARPS/HARPS-N DRS workflow).
  2. ``SCALPELSMethod`` (Collier Cameron et al. 2021, MNRAS 505, 1699): Shift-invariant
     CCF autocorrelation function (ACF) SVD projection.
  3. ``LineByLineMethod`` (Dumusque 2018; Artigau et al. 2022): Multi-order per-line RV
     extraction with 3-sigma MAD outlier rejection and inverse-variance aggregation.
  4. ``WobbleMethod`` (Bedell et al. 2019, AJ 158, 164): Joint rest-frame stellar template
     + BERV-shifted Earth-frame telluric optical depth optimization in ``ln lambda``.
  5. ``FFPrimeMethod`` (Aigrain et al. 2012, MNRAS 419, 3147): Linear decorrelation on
     a chromospheric/photospheric activity proxy (Ca II H&K S-index or CCF contrast)
     and its smoothed time derivative ``dS/dt``.
  6. ``YARARALiteMethod`` (Cretignier et al. 2020/2021, A&A 653, A43): Doppler-aligned
     rest-frame spectral residual ``r_0`` SVD/PCA decorrelation (zero planet absorption).
  7. ``MultidimGPMethod`` (Rajpaul et al. 2015, MNRAS 452, 2269): 3-output Quasi-Periodic
     GP on ``(RV, FWHM, BIS)``, predicting activity strictly from ``(FWHM, BIS)`` at test time.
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
    """Identify isolated photospheric absorption line centers and depths from a 1D template."""
    inv = 1.0 - np.asarray(template_1d, dtype=np.float64)
    length = inv.size
    trim = min(edge_trim, length // 8)
    peaks, props = find_peaks(inv[trim : length - trim], height=min_depth, distance=min_distance_px)
    centers = peaks + trim
    depths = np.asarray(props["peak_heights"], dtype=np.float64)
    return centers.astype(np.int64), depths


def _gauss_model(v: np.ndarray, c0: float, amp: float, mu: float, sig: float) -> np.ndarray:
    return c0 - amp * np.exp(-0.5 * ((v - mu) / sig) ** 2)


def compute_multiorder_ccf_and_indicators(
    flux_obs: np.ndarray,
    template: np.ndarray,
    grid: LogLambdaGridSpec,
    *,
    dq_mask: np.ndarray | None = None,
    vel_half_span_km_s: float = 16.0,
    vel_step_km_s: float = 0.25,
    edge_trim: int = 128,
) -> dict[str, np.ndarray]:
    """Compute coadded multi-order binary-mask CCF profiles, FWHM, Contrast, and BIS."""
    flux = np.asarray(flux_obs, dtype=np.float64)
    if flux.ndim == 2:
        flux = flux[:, None, :]
    tpl = np.asarray(template, dtype=np.float64)
    if tpl.ndim == 1:
        tpl = tpl[None, :]
    n_epochs, n_orders, length = flux.shape
    mask = np.ones_like(flux) if dq_mask is None else (np.asarray(dq_mask) > 0.5).astype(np.float64)
    if mask.ndim == 2:
        mask = mask[:, None, :]

    v_grid_km_s = np.arange(-vel_half_span_km_s, vel_half_span_km_s + 0.5 * vel_step_km_s, vel_step_km_s)
    n_v = v_grid_km_s.size
    trim = min(edge_trim, length // 8)
    sl = slice(trim, length - trim)

    x_c = np.linspace(-1.0, 1.0, length, dtype=np.float64)
    blaze_basis = np.stack([np.ones_like(x_c), x_c, x_c**2], axis=0)
    b_sl = blaze_basis[:, sl]

    ccf_sum = np.zeros((n_epochs, n_v), dtype=np.float64)
    used_orders = 0
    for o in range(n_orders):
        centers, depths = _detect_template_lines(tpl[o], edge_trim=edge_trim)
        if centers.size < 3:
            continue
        line_mask = np.zeros(length, dtype=np.float64)
        for c_idx, d_val in zip(centers, depths):
            line_mask[c_idx] = d_val
            if c_idx - 1 >= 0:
                line_mask[c_idx - 1] = 0.5 * d_val
            if c_idx + 1 < length:
                line_mask[c_idx + 1] = 0.5 * d_val
        w_sum = float(np.sum(line_mask))
        if w_sum <= 1e-12:
            continue
        line_mask /= w_sum
        mask_t = torch.from_numpy(line_mask)
        sm_sl = np.empty((n_v, length - 2 * trim), dtype=np.float64)
        for j, v_km in enumerate(v_grid_km_s):
            sm_sl[j] = fourier_doppler_shift_1d(mask_t, float(v_km * 1e3), grid).numpy()[sl]

        tpl_sl = tpl[o, sl]
        # Vectorized blaze removal + CCF projection per order
        for i in range(n_epochs):
            w_b = mask[i, o, sl]
            if float(np.sum(w_b)) < 32.0:
                continue
            a_mat = (tpl_sl[None, :] * b_sl).T * w_b[:, None]
            coef, *_ = np.linalg.lstsq(a_mat, flux[i, o, sl] * w_b, rcond=None)
            blaze_i = np.clip(coef @ b_sl, 0.5, 1.5)
            f_i = (flux[i, o, sl] / blaze_i) * w_b
            ccf_sum[i] += sm_sl @ f_i
        used_orders += 1

    if used_orders == 0:
        raise RuntimeError("no orders with sufficient absorption lines for CCF mask")

    ccf_all = np.empty((n_epochs, n_v), dtype=np.float64)
    rv_m_s = np.zeros(n_epochs, dtype=np.float64)
    fwhm_km_s = np.zeros(n_epochs, dtype=np.float64)
    contrast = np.zeros(n_epochs, dtype=np.float64)
    bis_m_s = np.zeros(n_epochs, dtype=np.float64)
    core = np.abs(v_grid_km_s) <= 10.0
    levels_top = np.linspace(0.15, 0.40, 6)
    levels_bot = np.linspace(0.60, 0.85, 6)

    for i in range(n_epochs):
        ccf_i = ccf_sum[i] / max(float(np.mean(ccf_sum[i])), 1e-6)
        ccf_all[i] = ccf_i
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

        norm_depth = (c0 - ccf_i) / max(amp, 1e-6)
        left_d = norm_depth[: min_idx + 1]
        left_v = v_grid_km_s[: min_idx + 1]
        right_d = norm_depth[min_idx:]
        right_v = v_grid_km_s[min_idx:]

        def _bis_mean(levels: np.ndarray) -> float:
            vl = np.interp(levels, left_d, left_v)
            vr = np.interp(levels, right_d[::-1], right_v[::-1])
            return float(np.mean(0.5 * (vl + vr)))

        bis_m_s[i] = (_bis_mean(levels_top) - _bis_mean(levels_bot)) * 1e3

    return {
        "v_grid_km_s": v_grid_km_s,
        "ccf": ccf_all,
        "rv_m_s": rv_m_s,
        "fwhm_km_s": fwhm_km_s,
        "contrast": contrast,
        "bis_m_s": bis_m_s,
    }


class CCFLinearDecorrMethod:
    """Classic HARPS/HARPS-N DRS RV + Ridge linear FWHM/BIS/Contrast decorrelation."""

    def __init__(self, grid: LogLambdaGridSpec, *, ridge_alpha: float = 1.0) -> None:
        self.grid = grid
        self.ridge_alpha = float(ridge_alpha)
        self.tm = TemplateMatchingBaseline(grid)
        self.template_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None

    @staticmethod
    def _extract_features(ind: dict[str, np.ndarray]) -> np.ndarray:
        return np.column_stack([ind["fwhm_km_s"], ind["bis_m_s"], ind["contrast"]])

    def fit(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
        *,
        rv_base: np.ndarray | None = None,
        ccf_ind: dict[str, np.ndarray] | None = None,
    ) -> "CCFLinearDecorrMethod":
        flux = np.asarray(flux_obs, dtype=np.float64)
        sig = np.full_like(flux, 0.003) if sigma_flux is None else sigma_flux
        if rv_base is None:
            self.tm.fit(flux_obs, dq_mask)
            rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        self.template_ = np.median(flux, axis=0)
        ind = ccf_ind if ccf_ind is not None else compute_multiorder_ccf_and_indicators(flux, self.template_, self.grid, dq_mask=dq_mask)
        feats = self._extract_features(ind)
        rv_c = rv_base - np.median(rv_base)
        mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.5)
        good = np.abs(rv_c) <= 5.0 * mad
        if int(np.sum(good)) < 5:
            good = np.ones(rv_base.size, dtype=bool)
        self.feat_mean_ = np.median(feats[good], axis=0)
        self.feat_std_ = np.maximum(np.std(feats[good], axis=0), 1e-8)
        x_norm = np.clip((feats[good] - self.feat_mean_) / self.feat_std_, -5.0, 5.0)
        design = np.column_stack([np.ones(x_norm.shape[0]), x_norm])
        reg = np.eye(design.shape[1]) * self.ridge_alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + reg, design.T @ rv_c[good])
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
        *,
        rv_base: np.ndarray | None = None,
        ccf_ind: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        assert self.template_ is not None and self.coef_ is not None
        assert self.feat_mean_ is not None and self.feat_std_ is not None
        sig = np.full_like(flux_obs, 0.003) if sigma_flux is None else sigma_flux
        if rv_base is None:
            rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        ind = ccf_ind if ccf_ind is not None else compute_multiorder_ccf_and_indicators(flux_obs, self.template_, self.grid, dq_mask=dq_mask)
        feats = self._extract_features(ind)
        x_norm = np.clip((feats - self.feat_mean_) / self.feat_std_, -5.0, 5.0)
        design = np.column_stack([np.ones(x_norm.shape[0]), x_norm])
        return rv_base - (design @ self.coef_)


class SCALPELSMethod:
    """SCALPELS (Collier Cameron et al. 2021): Shift-invariant CCF ACF PCA projection."""

    def __init__(self, grid: LogLambdaGridSpec, *, n_components: int = 4, ridge_alpha: float = 0.5) -> None:
        self.grid = grid
        self.n_components = int(n_components)
        self.ridge_alpha = float(ridge_alpha)
        self.tm = TemplateMatchingBaseline(grid)
        self.template_: np.ndarray | None = None
        self.acf_mean_: np.ndarray | None = None
        self.acf_vt_: np.ndarray | None = None
        self.rv_coef_: np.ndarray | None = None

    @staticmethod
    def _ccf_to_acf(ccf: np.ndarray) -> np.ndarray:
        depth = 1.0 - ccf
        spec = np.fft.rfft(depth, axis=-1)
        acf = np.fft.irfft(np.abs(spec) ** 2, n=depth.shape[-1], axis=-1)
        return acf[:, : depth.shape[-1] // 2]

    def fit(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
        *,
        rv_base: np.ndarray | None = None,
        ccf_ind: dict[str, np.ndarray] | None = None,
    ) -> "SCALPELSMethod":
        flux = np.asarray(flux_obs, dtype=np.float64)
        sig = np.full_like(flux, 0.003) if sigma_flux is None else sigma_flux
        if rv_base is None:
            self.tm.fit(flux_obs, dq_mask)
            rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        self.template_ = np.median(flux, axis=0)
        ind = ccf_ind if ccf_ind is not None else compute_multiorder_ccf_and_indicators(flux, self.template_, self.grid, dq_mask=dq_mask)
        acf = self._ccf_to_acf(ind["ccf"])
        rv_c = rv_base - np.median(rv_base)
        mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.5)
        good = np.abs(rv_c) <= 5.0 * mad
        if int(np.sum(good)) < 5:
            good = np.ones(rv_base.size, dtype=bool)
        self.acf_mean_ = np.mean(acf[good], axis=0)
        centered = acf[good] - self.acf_mean_[None, :]
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        k = min(self.n_components, vt.shape[0], max(int(np.sum(good)) - 3, 1))
        self.acf_vt_ = vt[:k]
        scores = centered @ self.acf_vt_.T
        self.score_std_ = np.maximum(np.std(scores, axis=0), 1e-8)
        s_norm = np.clip(scores / self.score_std_[None, :], -5.0, 5.0)
        design = np.column_stack([np.ones(s_norm.shape[0]), s_norm])
        reg = np.eye(design.shape[1]) * self.ridge_alpha
        reg[0, 0] = 0.0
        self.rv_coef_ = np.linalg.solve(design.T @ design + reg, design.T @ rv_c[good])
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        dq_mask: np.ndarray | None = None,
        sigma_flux: np.ndarray | None = None,
        *,
        rv_base: np.ndarray | None = None,
        ccf_ind: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        assert self.template_ is not None and self.acf_mean_ is not None
        assert self.acf_vt_ is not None and self.rv_coef_ is not None
        sig = np.full_like(flux_obs, 0.003) if sigma_flux is None else sigma_flux
        if rv_base is None:
            rv_base, _ = self.tm.predict(flux_obs, sig, dq_mask)
        ind = ccf_ind if ccf_ind is not None else compute_multiorder_ccf_and_indicators(flux_obs, self.template_, self.grid, dq_mask=dq_mask)
        acf = self._ccf_to_acf(ind["ccf"])
        scores = (acf - self.acf_mean_[None, :]) @ self.acf_vt_.T
        s_norm = np.clip(scores / self.score_std_[None, :], -5.0, 5.0)
        design = np.column_stack([np.ones(s_norm.shape[0]), s_norm])
        return rv_base - (design @ self.rv_coef_)


class LineByLineMethod:
    """Multi-order Line-by-Line (LBL, Dumusque 2018 / Artigau et al. 2022) with 3-sigma MAD clipping."""

    def __init__(self, grid: LogLambdaGridSpec, *, half_window_px: int = 8, edge_trim: int = 128) -> None:
        self.grid = grid
        self.half_window_px = int(half_window_px)
        self.edge_trim = int(edge_trim)
        self.template_: np.ndarray | None = None
        self.ds_dv_: np.ndarray | None = None
        self.line_centers_: list[np.ndarray] = []

    def fit(self, flux_obs: np.ndarray, dq_mask: np.ndarray | None = None) -> "LineByLineMethod":
        del dq_mask
        flux = np.asarray(flux_obs, dtype=np.float64)
        if flux.ndim == 2:
            flux = flux[:, None, :]
        self.template_ = np.median(flux, axis=0)  # [O, L]
        tpl_t = torch.from_numpy(self.template_)
        dv = 5.0
        sp = fourier_doppler_shift_1d(tpl_t, +dv, self.grid).numpy()
        sm = fourier_doppler_shift_1d(tpl_t, -dv, self.grid).numpy()
        self.ds_dv_ = (sp - sm) / (2.0 * dv)
        self.line_centers_ = [_detect_template_lines(self.template_[o], edge_trim=self.edge_trim)[0] for o in range(self.template_.shape[0])]
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.template_ is not None and self.ds_dv_ is not None
        flux = np.asarray(flux_obs, dtype=np.float64)
        sigma = np.maximum(np.asarray(sigma_flux, dtype=np.float64), 1e-6)
        if flux.ndim == 2:
            flux = flux[:, None, :]
            sigma = sigma[:, None, :]
        mask = np.ones_like(flux) if dq_mask is None else (np.asarray(dq_mask) > 0.5).astype(np.float64)
        if mask.ndim == 2:
            mask = mask[:, None, :]

        n_epochs, n_orders, length = flux.shape
        hw = self.half_window_px
        x_c = np.linspace(-1.0, 1.0, length, dtype=np.float64)
        basis = np.stack([np.ones_like(x_c), x_c, x_c**2], axis=0)

        rv_out = np.zeros(n_epochs, dtype=np.float64)
        for i in range(n_epochs):
            line_rvs: list[float] = []
            line_vars: list[float] = []
            for o in range(n_orders):
                centers = self.line_centers_[o]
                if centers.size == 0:
                    continue
                w_b = mask[i, o] / sigma[i, o]
                a_mat = (self.template_[o][None, :] * basis).T * w_b[:, None]
                coef, *_ = np.linalg.lstsq(a_mat, flux[i, o] * w_b, rcond=None)
                deblazed = flux[i, o] / np.clip(coef @ basis, 0.5, 1.5)
                inv_var = mask[i, o] / (sigma[i, o] ** 2)
                diff = deblazed - self.template_[o]
                jac = self.ds_dv_[o]
                for c_idx in centers:
                    lo, hi = max(0, int(c_idx) - hw), min(length, int(c_idx) + hw + 1)
                    if float(np.sum(mask[i, o, lo:hi])) < 5.0:
                        continue
                    w2 = inv_var[lo:hi]
                    j_l = jac[lo:hi]
                    den = float(np.sum(w2 * j_l * j_l))
                    if den <= 1e-18:
                        continue
                    v_l = float(np.sum(w2 * diff[lo:hi] * j_l) / den)
                    line_rvs.append(v_l)
                    line_vars.append(1.0 / den)

            if not line_rvs:
                continue
            rvs = np.asarray(line_rvs, dtype=np.float64)
            vars_ = np.asarray(line_vars, dtype=np.float64)
            med = float(np.median(rvs))
            mad = max(1.4826 * float(np.median(np.abs(rvs - med))), 1.0)
            keep = np.abs(rvs - med) <= 3.0 * mad
            if int(np.sum(keep)) < 3:
                keep = np.ones_like(rvs, dtype=bool)
            w_inv = 1.0 / vars_[keep]
            rv_out[i] = float(np.sum(w_inv * rvs[keep]) / np.sum(w_inv))
        return rv_out


class WobbleMethod:
    """Faithful ``wobble`` (Bedell et al. 2019): Joint stellar + BERV-shifted telluric model."""

    def __init__(self, grid: LogLambdaGridSpec, *, edge_trim: int = 128, steps: int = 60) -> None:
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


class FFPrimeMethod:
    """Aigrain et al. (2012) FF' activity decorrelation on an activity indicator + smoothed dS/dt."""

    def __init__(self, *, smooth_days: float = 3.0, ridge_alpha: float = 1.0) -> None:
        self.smooth_days = float(smooth_days)
        self.ridge_alpha = float(ridge_alpha)
        self.coef_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _features(self, bjd: np.ndarray, indicator: np.ndarray) -> np.ndarray:
        t = np.asarray(bjd, dtype=np.float64)
        s = np.asarray(indicator, dtype=np.float64)
        fin = np.isfinite(s)
        med = float(np.median(s[fin])) if np.any(fin) else 0.0
        s = np.where(fin, s, med)
        dt = t[None, :] - t[:, None]
        w = np.exp(-0.5 * (dt / self.smooth_days) ** 2)
        eff_n = w.sum(axis=1)
        y_bar = (w * s[None, :]).sum(axis=1) / np.maximum(eff_n, 1e-12)
        t_bar = (w * dt).sum(axis=1) / np.maximum(eff_n, 1e-12)
        dt_c = dt - t_bar[:, None]
        y_c = s[None, :] - y_bar[:, None]
        ds_dt = np.where(eff_n >= 2.5, (w * dt_c * y_c).sum(axis=1) / ((w * dt_c * dt_c).sum(axis=1) + 0.25 * self.smooth_days ** 2), 0.0)
        return np.column_stack([s, ds_dt])

    def fit(self, bjd: np.ndarray, rv_base: np.ndarray, indicator: np.ndarray) -> "FFPrimeMethod":
        feats = self._features(bjd, indicator)
        rv_c = rv_base - np.median(rv_base)
        mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.5)
        good = np.abs(rv_c) <= 5.0 * mad
        if int(np.sum(good)) < 5:
            good = np.ones(rv_base.size, dtype=bool)
        self.mean_ = np.median(feats[good], axis=0)
        self.std_ = np.maximum(np.std(feats[good], axis=0), 1e-8)
        x_n = np.clip((feats[good] - self.mean_) / self.std_, -5.0, 5.0)
        design = np.column_stack([np.ones(x_n.shape[0]), x_n])
        reg = np.eye(design.shape[1]) * self.ridge_alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + reg, design.T @ rv_c[good])
        return self

    def predict(self, bjd: np.ndarray, rv_base: np.ndarray, indicator: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None and self.mean_ is not None and self.std_ is not None
        feats = self._features(bjd, indicator)
        x_n = np.clip((feats - self.mean_) / self.std_, -5.0, 5.0)
        design = np.column_stack([np.ones(x_n.shape[0]), x_n])
        return rv_base - (design @ self.coef_)


class YARARALiteMethod:
    """YARARA-lite (Cretignier et al. 2020/2021): Rest-frame residual spectrum r_0 PCA decorrelation.

    Shifts each deblazed spectrum back by ``-v0`` into the stellar rest frame so planetary
    Doppler shifts are strictly removed from ``r_0``, extracts the top-K principal components
    of binned ``r_0``, and removes the correlated activity component via Ridge regression.
    """

    def __init__(self, grid: LogLambdaGridSpec, *, n_components: int = 5, bin_px: int = 32, ridge_alpha: float = 2.0) -> None:
        self.grid = grid
        self.n_components = int(n_components)
        self.bin_px = int(bin_px)
        self.ridge_alpha = float(ridge_alpha)
        self.template_: np.ndarray | None = None
        self.r0_mean_: np.ndarray | None = None
        self.vt_: np.ndarray | None = None
        self.score_std_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None

    def _binned_r0(self, flux_obs: np.ndarray, rv_base: np.ndarray, dq_mask: np.ndarray | None) -> np.ndarray:
        assert self.template_ is not None
        f = np.asarray(flux_obs, dtype=np.float32)
        n, o, length = f.shape
        tpl = self.template_.astype(np.float32)
        r0 = np.empty((n, o, length), dtype=np.float32)
        for i in range(0, n, 32):
            fb = torch.from_numpy(f[i : i + 32])
            vb = torch.from_numpy(np.asarray(rv_base[i : i + 32], dtype=np.float64))
            shifted = fourier_doppler_shift_1d(fb, -vb, self.grid).numpy()
            r0[i : i + 32] = shifted - tpl[None, :, :]
        if dq_mask is not None:
            r0 = np.where(np.asarray(dq_mask) > 0.5, r0, 0.0)
        r0 = np.clip(r0, -0.25, 0.25)
        n_bins = length // self.bin_px
        binned = r0[:, :, : n_bins * self.bin_px].reshape(n, o, n_bins, self.bin_px).mean(axis=-1)
        return binned.reshape(n, -1).astype(np.float64)

    def fit(
        self,
        flux_obs: np.ndarray,
        rv_base: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> "YARARALiteMethod":
        self.template_ = np.median(np.asarray(flux_obs, dtype=np.float32), axis=0)
        X = self._binned_r0(flux_obs, rv_base, dq_mask)
        rv_c = rv_base - np.median(rv_base)
        mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.5)
        good = np.abs(rv_c) <= 5.0 * mad
        if int(np.sum(good)) < 6:
            good = np.ones(rv_base.size, dtype=bool)
        self.r0_mean_ = np.mean(X[good], axis=0)
        Xc = X[good] - self.r0_mean_[None, :]
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0], max(int(np.sum(good)) - 3, 1))
        self.vt_ = vt[:k]
        scores = Xc @ self.vt_.T
        self.score_std_ = np.maximum(np.std(scores, axis=0), 1e-8)
        s_n = np.clip(scores / self.score_std_[None, :], -5.0, 5.0)
        design = np.column_stack([np.ones(s_n.shape[0]), s_n])
        reg = np.eye(design.shape[1]) * self.ridge_alpha
        reg[0, 0] = 0.0
        self.coef_ = np.linalg.solve(design.T @ design + reg, design.T @ rv_c[good])
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        rv_base: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self.r0_mean_ is not None and self.vt_ is not None and self.score_std_ is not None and self.coef_ is not None
        X = self._binned_r0(flux_obs, rv_base, dq_mask)
        scores = (X - self.r0_mean_[None, :]) @ self.vt_.T
        s_n = np.clip(scores / self.score_std_[None, :], -5.0, 5.0)
        design = np.column_stack([np.ones(s_n.shape[0]), s_n])
        return rv_base - (design @ self.coef_)


@dataclass
class _MultidimGPParams:
    decay_days: float = 65.0
    period_days: float = 27.0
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
    """Rajpaul et al. (2015) 3-output QP-GP on ``(RV, FWHM, BIS)``, predicting strictly from ``(FWHM, BIS)``."""

    def __init__(self, grid: LogLambdaGridSpec, *, rotation_period_days: float = 27.0) -> None:
        self.grid = grid
        self.params = _MultidimGPParams(period_days=float(rotation_period_days))
        self.template_: np.ndarray | None = None
        self.norm_stats_: dict[str, tuple[float, float]] = {}

    @staticmethod
    def _base_qp_kernel(dt: np.ndarray, decay: float, period: float, lscale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        exp_t = -0.5 * (dt / decay) ** 2
        arg = np.pi * dt / period
        per_t = -2.0 * (np.sin(arg) / lscale) ** 2
        k = np.exp(exp_t + per_t)
        g = -(dt / (decay**2)) - (2.0 * np.pi / (period * lscale**2)) * np.sin(2.0 * arg)
        dg = -(1.0 / (decay**2)) - (4.0 * np.pi**2 / (period**2 * lscale**2)) * np.cos(2.0 * arg)
        return k, g * k, -(dg + g * g) * k

    def _build_joint_cov(self, t: np.ndarray, p: _MultidimGPParams) -> np.ndarray:
        n = t.size
        dt = t[:, None] - t[None, :]
        k, dk, d2k = self._base_qp_kernel(dt, p.decay_days, p.period_days, p.length_scale)
        k_rr = (p.a_rv**2) * k + (p.b_rv**2) * d2k + (p.jit_rv**2 + 1e-4) * np.eye(n)
        k_ff = (p.a_fwhm**2) * k + (p.jit_fwhm**2 + 1e-4) * np.eye(n)
        k_bb = (p.a_bis**2) * k + (p.b_bis**2) * d2k + (p.jit_bis**2 + 1e-4) * np.eye(n)
        k_rf = (p.a_rv * p.a_fwhm) * k + (p.b_rv * p.a_fwhm) * dk
        k_rb = (p.a_rv * p.a_bis) * k + (p.b_rv * p.a_bis - p.a_rv * p.b_bis) * dk + (p.b_rv * p.b_bis) * d2k
        k_fb = (p.a_fwhm * p.a_bis) * k - (p.a_fwhm * p.b_bis) * dk
        return np.block([[k_rr, k_rf, k_rb], [k_rf.T, k_ff, k_fb], [k_rb.T, k_fb.T, k_bb]])

    def fit(
        self,
        bjd_train: np.ndarray,
        rv_base: np.ndarray,
        ccf_ind: dict[str, np.ndarray],
        *,
        max_points: int = 200,
    ) -> "MultidimGPMethod":
        t = np.asarray(bjd_train, dtype=np.float64)
        rv_c = rv_base - np.median(rv_base)
        mad = max(1.4826 * float(np.median(np.abs(rv_c))), 0.5)
        good = np.abs(rv_c) <= 5.0 * mad
        idx = np.where(good)[0]
        if idx.size > max_points:
            idx = idx[np.linspace(0, idx.size - 1, max_points, dtype=int)]
        t_sub = t[idx]
        rv = rv_c[idx] - np.mean(rv_c[idx])
        fwhm_m, fwhm_s = float(np.mean(ccf_ind["fwhm_km_s"][idx])), max(float(np.std(ccf_ind["fwhm_km_s"][idx])), 1e-6)
        bis_m, bis_s = float(np.mean(ccf_ind["bis_m_s"][idx])), max(float(np.std(ccf_ind["bis_m_s"][idx])), 1e-6)
        self.norm_stats_ = {"fwhm": (fwhm_m, fwhm_s), "bis": (bis_m, bis_s)}
        f_n = np.clip((ccf_ind["fwhm_km_s"][idx] - fwhm_m) / fwhm_s, -5.0, 5.0)
        b_n = np.clip((ccf_ind["bis_m_s"][idx] - bis_m) / bis_s, -5.0, 5.0)
        y_all = np.concatenate([rv, f_n, b_n])

        def _nll(theta: np.ndarray) -> float:
            p = _MultidimGPParams(
                decay_days=float(np.exp(theta[0])),
                period_days=self.params.period_days,
                length_scale=float(np.exp(theta[1])),
                a_rv=float(theta[2]), b_rv=float(theta[3]),
                a_fwhm=float(theta[4]), a_bis=float(theta[5]), b_bis=float(theta[6]),
                jit_rv=float(np.exp(theta[7])), jit_fwhm=float(np.exp(theta[8])), jit_bis=float(np.exp(theta[9])),
            )
            cov = self._build_joint_cov(t_sub, p)
            try:
                chol = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y_all))
            logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            return 0.5 * (float(y_all @ alpha) + logdet + y_all.size * np.log(2.0 * np.pi))

        x0 = np.array([np.log(65.0), np.log(0.6), 1.5, 0.5, 1.0, 0.8, 0.4, np.log(0.6), np.log(0.4), np.log(0.4)])
        bounds = [
            (np.log(15.0), np.log(300.0)), (np.log(0.2), np.log(2.5)),
            (-10.0, 10.0), (-10.0, 10.0), (-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0),
            (np.log(0.1), np.log(5.0)), (np.log(0.05), np.log(3.0)), (np.log(0.05), np.log(3.0)),
        ]
        res = minimize(_nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 60})
        th = res.x
        self.params = _MultidimGPParams(
            decay_days=float(np.exp(th[0])), period_days=self.params.period_days,
            length_scale=float(np.exp(th[1])), a_rv=float(th[2]), b_rv=float(th[3]),
            a_fwhm=float(th[4]), a_bis=float(th[5]), b_bis=float(th[6]),
            jit_rv=float(np.exp(th[7])), jit_fwhm=float(np.exp(th[8])), jit_bis=float(np.exp(th[9])),
        )
        return self

    def predict(
        self,
        bjd_eval: np.ndarray,
        rv_base: np.ndarray,
        ccf_ind: dict[str, np.ndarray],
    ) -> np.ndarray:
        t = np.asarray(bjd_eval, dtype=np.float64)
        n = t.size
        f_m, f_s = self.norm_stats_["fwhm"]
        b_m, b_s = self.norm_stats_["bis"]
        f_n = np.clip((ccf_ind["fwhm_km_s"] - f_m) / f_s, -5.0, 5.0)
        b_n = np.clip((ccf_ind["bis_m_s"] - b_m) / b_s, -5.0, 5.0)
        y_ind = np.concatenate([f_n, b_n])
        cov = self._build_joint_cov(t, self.params)
        k_r_ind = cov[:n, n:]
        k_ind_ind = cov[n:, n:]
        rv_act = k_r_ind @ np.linalg.solve(k_ind_ind, y_ind)
        return rv_base - rv_act
