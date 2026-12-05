"""Gate 2: Classical EPRV baselines in ``ln lambda`` and time series.

Implements three standard EPRV benchmarks:
  1. ``TemplateMatchingBaseline``: SERVAL/TERRA-style inverse-variance weighted
     least-squares Doppler + smooth blaze alignment against a coadded template.
  2. ``PCADisentangleBaseline``: SCALPELS/wobble-style linear spectral
     disentangling projecting out low-rank activity/telluric SVD modes orthogonal
     to the pure Doppler derivative ``ds_0 / d(ln lambda)``.
  3. ``QuasiPeriodicGPBaseline``: Quasi-periodic Gaussian Process regression on
     template-matching RVs (strong time-series stellar-activity baseline).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
import torch

from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.forward_model import fourier_doppler_shift_1d


def _build_blaze_basis(length: int, poly_degree: int = 2) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, length, dtype=np.float64)
    return np.stack([x**k for k in range(poly_degree + 1)], axis=0)  # [P, L]


class TemplateMatchingBaseline:
    """SERVAL/TERRA-style weighted least-squares template matching in ``ln lambda``."""

    def __init__(
        self,
        grid: LogLambdaGridSpec,
        *,
        poly_degree: int = 2,
        edge_trim: int = 128,
        num_iters: int = 4,
        sigma_clip: float = 4.0,
    ) -> None:
        self.grid = grid
        self.poly_degree = int(poly_degree)
        self.edge_trim = int(edge_trim)
        self.num_iters = int(num_iters)
        self.sigma_clip = float(sigma_clip)
        self.template_: np.ndarray | None = None  # [O, L], float64
        self.ds_dv_: np.ndarray | None = None  # [O, L], float64

    def fit(self, flux_obs: np.ndarray, dq_mask: np.ndarray | None = None) -> "TemplateMatchingBaseline":
        flux = np.asarray(flux_obs, dtype=np.float64)
        if dq_mask is not None:
            m = (np.asarray(dq_mask) > 0.5).astype(np.float64)
            num = np.sum(flux * m, axis=0)
            den = np.maximum(np.sum(m, axis=0), 1.0)
            tpl = num / den
        else:
            tpl = np.median(flux, axis=0)
        self.template_ = tpl.astype(np.float64)

        # Compute exact Doppler derivative ds/dv via central Fourier shift (+/- 5 m/s)
        tpl_t = torch.from_numpy(self.template_)
        dv = 5.0
        s_plus = fourier_doppler_shift_1d(tpl_t, +dv, self.grid).numpy()
        s_minus = fourier_doppler_shift_1d(tpl_t, -dv, self.grid).numpy()
        self.ds_dv_ = (s_plus - s_minus) / (2.0 * dv)
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(rv_m_s [N], flux_model [N, O, L])``."""
        if self.template_ is None or self.ds_dv_ is None:
            raise RuntimeError("call fit() before predict()")
        flux = np.asarray(flux_obs, dtype=np.float64)
        sigma = np.maximum(np.asarray(sigma_flux, dtype=np.float64), 1e-6)
        mask = np.ones_like(flux, dtype=np.float64) if dq_mask is None else (np.asarray(dq_mask) > 0.5).astype(np.float64)

        n_epochs, n_orders, length = flux.shape
        trim = min(self.edge_trim, length // 8)
        valid_sl = np.zeros(length, dtype=bool)
        valid_sl[trim : length - trim] = True

        blaze_basis = _build_blaze_basis(length, self.poly_degree)  # [P, L]
        tpl_t = torch.from_numpy(self.template_)
        rv_out = np.zeros(n_epochs, dtype=np.float64)
        model_out = np.empty((n_epochs, n_orders, length), dtype=np.float32)

        for i in range(n_epochs):
            v_cur = 0.0
            blaze_cur = np.ones((n_orders, length), dtype=np.float64)
            for it in range(self.num_iters):
                s_cur = fourier_doppler_shift_1d(tpl_t, v_cur, self.grid).numpy()  # [O, L]
                if it == 0:
                    clip_mask = np.ones((n_orders, length), dtype=np.float64)
                else:
                    r_sig = np.abs(flux[i] - s_cur * blaze_cur) / sigma[i]
                    clip_mask = (r_sig <= self.sigma_clip).astype(np.float64)

                # Fit smooth multiplicative blaze per order
                for o in range(n_orders):
                    w = (mask[i, o] * clip_mask[o] * valid_sl) / sigma[i, o]
                    # Design: s_cur * blaze_basis
                    a_mat = (s_cur[o][None, :] * blaze_basis).T * w[:, None]  # [L, P]
                    b_vec = flux[i, o] * w
                    coef, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
                    blaze_cur[o] = np.clip(coef @ blaze_basis, 0.5, 1.5)

                # Gauss-Newton update on RV across all orders
                resid = flux[i] - s_cur * blaze_cur
                jac = self.ds_dv_ * blaze_cur
                w2 = (mask[i] * clip_mask * valid_sl[None, :]) / (sigma[i] ** 2)
                num = float(np.sum(w2 * resid * jac))
                den = float(np.sum(w2 * jac * jac))
                if den > 1e-20:
                    v_cur += num / den

            rv_out[i] = v_cur
            s_final = fourier_doppler_shift_1d(tpl_t, v_cur, self.grid).numpy()
            model_out[i] = (s_final * blaze_cur).astype(np.float32)

        return rv_out, model_out


class PCADisentangleBaseline:
    """SCALPELS/wobble-style SVD spectral disentangling orthogonal to Doppler shift."""

    def __init__(
        self,
        grid: LogLambdaGridSpec,
        *,
        n_components: int = 6,
        poly_degree: int = 2,
        edge_trim: int = 128,
    ) -> None:
        self.grid = grid
        self.n_components = int(n_components)
        self.poly_degree = int(poly_degree)
        self.edge_trim = int(edge_trim)
        self.tm = TemplateMatchingBaseline(grid, poly_degree=poly_degree, edge_trim=edge_trim)
        self.basis_: np.ndarray | None = None  # [K, O*L]

    def fit(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> "PCADisentangleBaseline":
        self.tm.fit(flux_obs, dq_mask)
        _, model_train = self.tm.predict(flux_obs, sigma_flux, dq_mask)
        resid = np.asarray(flux_obs, dtype=np.float64) - np.asarray(model_train, dtype=np.float64)
        mask = np.ones_like(resid) if dq_mask is None else (np.asarray(dq_mask) > 0.5).astype(np.float64)
        resid = resid * mask

        n_epochs, n_orders, length = resid.shape
        trim = min(self.edge_trim, length // 8)
        resid[:, :, :trim] = 0.0
        resid[:, :, length - trim :] = 0.0

        # Orthogonalize training residuals against the pure Doppler derivative ds_dv
        assert self.tm.ds_dv_ is not None
        d_vec = self.tm.ds_dv_.reshape(-1).copy()
        d_vec[:trim] = 0.0
        d_vec[length - trim :] = 0.0
        d_norm = float(np.linalg.norm(d_vec))
        if d_norm > 1e-12:
            d_unit = d_vec / d_norm
        else:
            d_unit = np.zeros_like(d_vec)

        mat = resid.reshape(n_epochs, -1)
        mat = mat - np.outer(mat @ d_unit, d_unit)

        _, _, vt = np.linalg.svd(mat, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        basis = vt[:k].copy()
        # Re-orthogonalize basis strictly against Doppler derivative
        if d_norm > 1e-12:
            basis = basis - np.outer(basis @ d_unit, d_unit)
            norms = np.linalg.norm(basis, axis=1, keepdims=True)
            basis = basis / np.maximum(norms, 1e-12)
        self.basis_ = basis
        return self

    def predict(
        self,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.basis_ is None or self.tm.template_ is None or self.tm.ds_dv_ is None:
            raise RuntimeError("call fit() before predict()")
        rv_init, model_init = self.tm.predict(flux_obs, sigma_flux, dq_mask)
        flux = np.asarray(flux_obs, dtype=np.float64)
        sigma = np.maximum(np.asarray(sigma_flux, dtype=np.float64), 1e-6)
        mask = np.ones_like(flux) if dq_mask is None else (np.asarray(dq_mask) > 0.5).astype(np.float64)

        n_epochs, n_orders, length = flux.shape
        trim = min(self.edge_trim, length // 8)
        valid_sl = np.zeros(length, dtype=bool)
        valid_sl[trim : length - trim] = True

        # Jointly solve for [delta_v, pca_weights] on residual around initial template match
        d_vec = self.tm.ds_dv_.reshape(-1)
        design_base = np.vstack([d_vec[None, :], self.basis_]).T  # [O*L, 1 + K]

        rv_out = np.zeros(n_epochs, dtype=np.float64)
        model_out = np.empty_like(model_init)
        for i in range(n_epochs):
            resid_i = (flux[i] - model_init[i].astype(np.float64)).reshape(-1)
            w_i = ((mask[i] * valid_sl[None, :]) / sigma[i]).reshape(-1)
            coef, *_ = np.linalg.lstsq(design_base * w_i[:, None], resid_i * w_i, rcond=None)
            dv_corr = float(coef[0])
            act_corr = (coef[1:] @ self.basis_).reshape(n_orders, length)
            rv_out[i] = rv_init[i] + dv_corr
            model_out[i] = (
                model_init[i].astype(np.float64) + dv_corr * self.tm.ds_dv_ + act_corr
            ).astype(np.float32)

        return rv_out, model_out


@dataclass
class QuasiPeriodicGPParams:
    amp_m_s: float = 1.5
    decay_days: float = 60.0
    period_days: float = 25.4
    length_scale: float = 0.5
    jitter_m_s: float = 0.4


class QuasiPeriodicGPBaseline:
    """Quasi-periodic GP regression on template-matching RVs."""

    def __init__(self, grid: LogLambdaGridSpec, *, rotation_period_days: float = 25.4) -> None:
        self.tm = TemplateMatchingBaseline(grid)
        self.params = QuasiPeriodicGPParams(period_days=float(rotation_period_days))

    @staticmethod
    def _kernel(t1: np.ndarray, t2: np.ndarray, p: QuasiPeriodicGPParams) -> np.ndarray:
        dt = t1[:, None] - t2[None, :]
        exp_term = -0.5 * (dt / p.decay_days) ** 2
        per_term = -2.0 * (np.sin(np.pi * dt / p.period_days) / p.length_scale) ** 2
        return (p.amp_m_s**2) * np.exp(exp_term + per_term)

    def fit(
        self,
        bjd_train: np.ndarray,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> "QuasiPeriodicGPBaseline":
        self.tm.fit(flux_obs, dq_mask)
        rv_train, _ = self.tm.predict(flux_obs, sigma_flux, dq_mask)
        t = np.asarray(bjd_train, dtype=np.float64)
        y = rv_train - float(np.mean(rv_train))

        def _nll(theta: np.ndarray) -> float:
            amp, decay, lscale, jit = np.exp(theta)
            p = QuasiPeriodicGPParams(
                amp_m_s=float(amp),
                decay_days=float(decay),
                period_days=self.params.period_days,
                length_scale=float(lscale),
                jitter_m_s=float(jit),
            )
            k_mat = self._kernel(t, t, p) + (p.jitter_m_s**2 + 1e-6) * np.eye(t.size)
            try:
                chol = np.linalg.cholesky(k_mat)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, y))
            logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            return 0.5 * (float(y @ alpha) + logdet + t.size * np.log(2.0 * np.pi))

        x0 = np.log([max(float(np.std(y)), 0.3), 60.0, 0.6, 0.4])
        bounds = [(np.log(0.05), np.log(20.0)), (np.log(10.0), np.log(400.0)), (np.log(0.15), np.log(3.0)), (np.log(0.05), np.log(5.0))]
        res = minimize(_nll, x0, method="L-BFGS-B", bounds=bounds)
        if res.success:
            amp, decay, lscale, jit = np.exp(res.x)
            self.params = QuasiPeriodicGPParams(
                amp_m_s=float(amp),
                decay_days=float(decay),
                period_days=self.params.period_days,
                length_scale=float(lscale),
                jitter_m_s=float(jit),
            )
        return self

    def predict(
        self,
        bjd_eval: np.ndarray,
        flux_obs: np.ndarray,
        sigma_flux: np.ndarray,
        dq_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Subtract leave-one-out GP activity prediction from test template-matching RVs."""
        rv_raw, model_tm = self.tm.predict(flux_obs, sigma_flux, dq_mask)
        t = np.asarray(bjd_eval, dtype=np.float64)
        mean_rv = float(np.mean(rv_raw))
        y = rv_raw - mean_rv

        k_mat = self._kernel(t, t, self.params) + (self.params.jitter_m_s**2 + 1e-6) * np.eye(t.size)
        k_inv = np.linalg.inv(k_mat)
        alpha = k_inv @ y
        # Closed-form leave-one-out GP predictive residual: r_loo_i = alpha_i / [K^-1]_ii
        # (subtracting the GP activity prediction leaves the LOO residual)
        rv_resid = alpha / np.maximum(np.diag(k_inv), 1e-12)
        return rv_resid, model_tm
