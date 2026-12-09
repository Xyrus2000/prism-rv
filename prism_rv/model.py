"""Compact physics-informed, Doppler-gauge-invariant RV activity model (NCM-RV v6).

Replaces the high-dimensional pixel-indexed ``activity_basis`` (~500k-983k params)
with exact, closed-form, ``v_sys``-invariant photospheric line-shape and chromatic
observables extracted from the zero-RV residual ``r_0 = shift(deblazed, -v_0) - s_0``:

1. Per-order chromatic RV residuals ``v_o - v_0`` (identically 0 for achromatic planets,
   nonzero for wavelength-dependent starspot contrast).
2. Line-depth / contrast projection ``<r_0, 1 - s_0>`` (effective temperature changes).
3. Line-width / FWHM projection ``<r_0, d^2 s_0 / dv^2>`` (Zeeman / PSF broadening).
4. Line-asymmetry / BIS projection ``<r_0, d^3 s_0 / dv^3 |_orth d1>`` (convective
   blueshift suppression, Gram-Schmidt orthogonalized to ``d s_0 / dv``).
5. Whitened residual scatter per order and blue-to-red chromatic slopes.

Because the learnable activity head has only ~500 parameters (a ~1,700x reduction vs
``MultiscaleRVModel``), it cannot memorize finite quiet-star datasets and transfers
zero-shot across arbitrary systemic velocities ``v_sys`` and spectral types.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.forward_model import fourier_doppler_shift_1d


def robust_masked_inpaint_1d(
    flux: torch.Tensor,
    dq_mask: torch.Tensor,
    *,
    kernel_size: int = 11,
) -> torch.Tensor:
    """Replace masked bad pixels / cosmic rays with local weighted-average flux."""
    valid = (dq_mask > 0.5).to(dtype=flux.dtype)
    pad = kernel_size // 2
    num = F.avg_pool1d(
        F.pad(flux * valid, (pad, pad), mode="reflect"),
        kernel_size=kernel_size,
        stride=1,
    )
    den = F.avg_pool1d(
        F.pad(valid, (pad, pad), mode="reflect"),
        kernel_size=kernel_size,
        stride=1,
    )
    fallback = num / torch.clamp(den, min=1e-6)
    return torch.where(valid > 0.5, flux, fallback)


class PhysicsInvariantRVModel(nn.Module):
    """Exact Doppler-gauge-invariant & ``v_sys``-invariant compact EPRV model (~500 params)."""

    def __init__(
        self,
        grid: LogLambdaGridSpec,
        template_init: torch.Tensor,
        *,
        num_orders: int = 15,
        poly_degree: int = 2,
        edge_trim: int = 128,
        hidden_dim: int = 16,
        dropout: float = 0.2,
        use_teff_conditioning: bool = False,
        snr_gate_ref: float = 0.0,
        adaptive_depth_bins: bool = True,
        gn_iters: int = 2,
    ) -> None:
        super().__init__()
        self.grid = grid
        self.num_orders = int(num_orders)
        self.poly_degree = int(poly_degree)
        self.edge_trim = int(edge_trim)
        self.use_teff_conditioning = bool(use_teff_conditioning)
        self.snr_gate_ref = float(snr_gate_ref)
        self.adaptive_depth_bins = bool(adaptive_depth_bins)
        self.gn_iters = max(int(gn_iters), 2)

        tpl = template_init.to(dtype=torch.float32)
        if tpl.ndim == 1:
            tpl = tpl.unsqueeze(0)
        tpl = tpl.unsqueeze(0)  # [1, O, L]
        length = int(tpl.shape[-1])
        self.register_buffer("stellar_template", tpl.clone())

        # Precompute polynomial blaze basis [P, L]
        x_coord = torch.linspace(-1.0, 1.0, length, dtype=torch.float32)
        blaze_basis = torch.stack([x_coord**k for k in range(self.poly_degree + 1)], dim=0)
        self.register_buffer("blaze_basis", blaze_basis)

        # Normalized order coordinate [-1, 1] for blue-to-red chromatic slope
        o_coord = torch.linspace(-1.0, 1.0, self.num_orders, dtype=torch.float32)
        self.register_buffer("order_coord", o_coord)

        # Feature vector per epoch:
        #   - 5 global moments: [chrom_rv_slope, depth_mean, fwhm_mean, bis_mean, rms_mean]
        #   - 4 chromatic slopes (blue->red): [depth_slope, fwhm_slope, bis_slope, rms_slope]
        #   - O per-order chromatic RV residuals (v_o - v_0)
        #   - 18 line-depth-stratified convective-blueshift & core-emission features:
        #       4 depth bins x (dv, contrast, fwhm, bis) + (v_shallow - v_deep) + core_fill_in
        #   - 3 epoch telemetry (NO BERV!): [lsf_fwhm, airmass, snr]
        self.base_dim = 5 + 4 + self.num_orders + 18 + 3
        # Optional T_eff conditioning duplicates features multiplied by star's template line-depth proxy z_teff
        self.in_dim = 2 * self.base_dim if self.use_teff_conditioning else self.base_dim

        # Tiny residual linear + MLP head (~500 trainable parameters), zero-initialized
        # so the model starts at exact frozen-template Gauss-Newton (SERVAL-equivalent)
        self.linear_head = nn.Linear(self.in_dim, 1)
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim > 0:
            self.mlp_head: nn.Module | None = nn.Sequential(
                nn.Linear(self.in_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(self.hidden_dim, 1),
            )
            nn.init.zeros_(self.mlp_head[-1].weight)
            nn.init.zeros_(self.mlp_head[-1].bias)
        else:
            self.mlp_head = None
        nn.init.zeros_(self.linear_head.weight)
        nn.init.zeros_(self.linear_head.bias)

    def _compute_template_derivatives(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact finite-difference velocity derivatives of ``stellar_template``:
        ``(d0_depth, d1, d2, d3_orth)``, all shape ``[1, O, L]`` in ``float64``.

        Science intuition:
          - ``d1`` (1st derivative): a pure Doppler shift (planet OR starspot) moves the
            spectrum along ``d1``.
          - ``d2`` (2nd derivative): changes in line width (FWHM, e.g. magnetic Zeeman
            broadening or PSF changes) project onto ``d2``.
          - ``d3_orth`` (3rd derivative, orthogonalized to ``d1``): line asymmetry (BIS,
            caused by starspots/faculae distorting convective blueshift). Gram-Schmidt
            orthogonalization against ``d1`` guarantees a true planet shift never leaks
            into the asymmetry indicator.
          - ``d0_depth`` (1 - s0): overall line-depth/contrast changes (temperature changes
            from dark spots or bright faculae).
        """
        # Step size dv = 250 m/s (~0.3 px) gives clean 2nd & 3rd derivatives without noise amplification
        dv1 = 5.0
        sp1 = fourier_doppler_shift_1d(self.stellar_template, +dv1, self.grid).to(torch.float64)
        sm1 = fourier_doppler_shift_1d(self.stellar_template, -dv1, self.grid).to(torch.float64)
        d1 = (sp1 - sm1) / (2.0 * dv1)

        dv = 250.0
        s0 = self.stellar_template.to(torch.float64)
        s_p1 = fourier_doppler_shift_1d(self.stellar_template, +dv, self.grid).to(torch.float64)
        s_m1 = fourier_doppler_shift_1d(self.stellar_template, -dv, self.grid).to(torch.float64)
        s_p2 = fourier_doppler_shift_1d(self.stellar_template, +2.0 * dv, self.grid).to(torch.float64)
        s_m2 = fourier_doppler_shift_1d(self.stellar_template, -2.0 * dv, self.grid).to(torch.float64)

        d2 = (s_p1 - 2.0 * s0 + s_m1) / (dv * dv)
        d3 = (s_p2 - 2.0 * s_p1 + 2.0 * s_m1 - s_m2) / (2.0 * dv * dv * dv)

        # Gram-Schmidt orthogonalize d3 against d1 per order so BIS is strictly orthogonal to Doppler shift
        num = (d3 * d1).sum(dim=-1, keepdim=True)
        den = torch.clamp((d1 * d1).sum(dim=-1, keepdim=True), min=1e-24)
        d3_orth = d3 - (num / den) * d1

        # Line depth / contrast mode (1 - s0), orthogonalized against constant continuum
        d0_depth = 1.0 - s0
        d0_depth = d0_depth - d0_depth.mean(dim=-1, keepdim=True)
        return d0_depth, d1, d2, d3_orth

    def _fit_blaze(self, ratio_obs: torch.Tensor, dq_mask: torch.Tensor) -> torch.Tensor:
        b, o, length = ratio_obs.shape
        trim = min(self.edge_trim, length // 8)
        valid = (dq_mask > 0.5).to(dtype=torch.float64)
        valid[..., :trim] = 0.0
        valid[..., length - trim :] = 0.0

        basis = self.blaze_basis.to(dtype=torch.float64)
        y = ratio_obs.to(dtype=torch.float64)
        bw = basis[None, None, :, :] * valid[:, :, None, :]
        ata = torch.einsum("bopl,boql->bopq", bw, basis[None, None, :, :].expand(b, o, -1, -1))
        ata = ata + 1e-6 * torch.eye(self.poly_degree + 1, device=y.device, dtype=torch.float64)[None, None]
        atb = torch.einsum("bopl,bol->bop", bw, y)
        coef = torch.linalg.solve(ata, atb.unsqueeze(-1)).squeeze(-1)
        blaze = torch.einsum("bop,pl->bol", coef, basis)
        return torch.clamp(blaze, min=0.5, max=1.5).to(dtype=ratio_obs.dtype)

    def _initial_gauss_newton_rv(
        self,
        deblazed: torch.Tensor,
        sigma_flux: torch.Tensor,
        dq_mask: torch.Tensor,
        ds_dv: torch.Tensor,
        *,
        num_iters: int = 2,
    ) -> torch.Tensor:
        b, _o, length = deblazed.shape
        trim = min(self.edge_trim, length // 8)
        sl = slice(trim, length - trim)

        w = (dq_mask[..., sl] > 0.5).to(dtype=torch.float64) / torch.clamp(
            sigma_flux[..., sl].to(dtype=torch.float64), min=1e-5
        ).square()
        d64 = ds_dv[..., sl].to(dtype=torch.float64)
        den = torch.clamp((w * d64 * d64).sum(dim=(-2, -1)), min=1e-18)

        v_cur = torch.zeros(b, device=deblazed.device, dtype=torch.float64)
        tpl_exp = self.stellar_template.expand(b, -1, -1)
        for it in range(num_iters):
            s_cur = fourier_doppler_shift_1d(tpl_exp, v_cur, self.grid)
            diff = (deblazed[..., sl] - s_cur[..., sl]).to(dtype=torch.float64)
            if it > 0:
                clip = (diff.abs() <= 4.0 * torch.clamp(sigma_flux[..., sl].to(dtype=torch.float64), min=1e-5)).to(
                    dtype=torch.float64
                )
                w_eff = w * clip
                den_eff = torch.clamp((w_eff * d64 * d64).sum(dim=(-2, -1)), min=1e-18)
                v_cur = v_cur + (w_eff * diff * d64).sum(dim=(-2, -1)) / den_eff
            else:
                v_cur = v_cur + (w * diff * d64).sum(dim=(-2, -1)) / den
        return v_cur

    def extract_physics_features(
        self,
        flux_obs: torch.Tensor,
        sigma_flux: torch.Tensor,
        dq_mask: torch.Tensor,
        epoch_cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(v0_m_s [B] float64, raw_features [B, in_dim] float32)``."""
        length = int(flux_obs.shape[-1])
        trim = min(self.edge_trim, length // 8)
        sl = slice(trim, length - trim)

        clean_in = robust_masked_inpaint_1d(flux_obs, dq_mask)
        ratio = clean_in / torch.clamp(self.stellar_template, min=0.15)
        blaze = self._fit_blaze(ratio, dq_mask)
        deblazed = clean_in / torch.clamp(blaze, min=0.5)

        # Initial Gauss-Newton RV estimate (v0): aligns each observation to the frozen template.
        # On high-res optical FGK stars, 2 iterations suffice; on red-optical M dwarfs with
        # shifting Earth-atmosphere (telluric) absorption lines, gn_iters=6-8 allows the
        # 4-sigma outlier clip on iterations >= 1 to reject telluric lines and converge cleanly.
        d0_depth, d1, d2, d3_orth = self._compute_template_derivatives()
        v0 = self._initial_gauss_newton_rv(deblazed, sigma_flux, dq_mask, d1, num_iters=self.gn_iters)

        # Exact Doppler-gauge-invariant zero-RV residual r_0:
        # Shifting the observation BACK by -v0 removes ALL pure Doppler motion (both planets
        # and systemic velocity v_sys). Whatever remains in r_0 is strictly line-shape
        # distortion (stellar activity, PSF/LSF drift, tellurics) — making the downstream
        # activity model mathematically blind to planets.
        deblazed_rest = fourier_doppler_shift_1d(deblazed, -v0, self.grid)
        r0 = (deblazed_rest - self.stellar_template).to(torch.float64)

        sig_sl = torch.clamp(sigma_flux[..., sl].to(torch.float64), min=1e-4)
        valid = (dq_mask[..., sl] > 0.5).to(torch.float64)
        # 4-sigma outlier rejection in r_0 so cosmic rays never corrupt line moments
        r0_sl = r0[..., sl]
        inlier = (r0_sl.abs() <= 4.0 * sig_sl).to(torch.float64)
        w = valid * inlier / (sig_sl * sig_sl)

        def _proj(basis: torch.Tensor) -> torch.Tensor:
            b_sl = basis[..., sl]
            num = (w * r0_sl * b_sl).sum(dim=-1)  # [B, O]
            den = torch.clamp((w * b_sl * b_sl).sum(dim=-1), min=1e-18)
            return num / den

        # 1. Per-order chromatic RV residual: v_o - v_0 (m/s), clipped to [-50, 50] m/s
        dv_order = torch.clamp(_proj(d1), -50.0, 50.0)  # [B, O]
        # 2. Line-depth / contrast perturbation (dimensionless, typical ~1e-3 -> scale to O(1))
        c_depth = _proj(d0_depth)  # [B, O]
        # 3. Line-width / FWHM perturbation: units (m/s)^2, divide by (1 km/s)^2 = 1e6 -> O(1)
        c_fwhm = _proj(d2) * 1e-6  # [B, O]
        # 4. Line-asymmetry / BIS perturbation: units (m/s)^3, divide by (1 km/s)^3 = 1e9 -> O(1)
        c_bis = _proj(d3_orth) * 1e-9  # [B, O]
        # 5. Whitened residual RMS per order
        w_sum = torch.clamp((valid * inlier).sum(dim=-1), min=1.0)
        c_rms = torch.sqrt(torch.clamp(((r0_sl / sig_sl).square() * valid * inlier).sum(dim=-1) / w_sum, min=1e-6))

        # Order-wise mean and blue-to-red chromatic slope
        oc = self.order_coord.to(torch.float64)[None, :]  # [1, O]
        oc_norm = float((oc * oc).sum().item()) + 1e-6

        def _mean_and_slope(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m = x.mean(dim=-1, keepdim=True)
            s = ((x - m) * oc).sum(dim=-1, keepdim=True) / oc_norm
            return m, s

        _, dv_slope = _mean_and_slope(dv_order)
        depth_m, depth_s = _mean_and_slope(c_depth)
        fwhm_m, fwhm_s = _mean_and_slope(c_fwhm)
        bis_m, bis_s = _mean_and_slope(c_bis)
        rms_m, rms_s = _mean_and_slope(c_rms)

        # 6. Line-depth-stratified convective-blueshift & core-emission moments (4 photospheric depth bins)
        # Shallow lines form deep in the photosphere (strong convective blueshift); deep lines form high (weak CB).
        # Thus (v_shallow - v_deep) is 100% blind to planets and directly tracks facular convective suppression!
        tpl_depth = (1.0 - self.stellar_template[..., sl].to(torch.float64))  # [1, O, L_sl]
        if self.adaptive_depth_bins:
            # Lower-resolution spectrographs (e.g. SOPHIE R=40k-75k, ELODIE R=42k) smear
            # narrow absorption lines out so their peak depths shrink while total area
            # (equivalent width) stays constant. Scaling the bin edges by the template's
            # 98th-percentile depth keeps all 4 shallow-to-deep bins populated across
            # instruments, while leaving HARPS/ESPRESSO (p98 >= 0.70) at scale = 1.0.
            p98_depth = float(torch.quantile(tpl_depth.reshape(-1), 0.98).item())
            d_scale = float(np.clip(p98_depth / 0.70, 0.35, 1.0))
        else:
            d_scale = 1.0
        depth_edges = (
            (0.03 * d_scale, 0.18 * d_scale),
            (0.18 * d_scale, 0.35 * d_scale),
            (0.35 * d_scale, 0.60 * d_scale),
            (0.60 * d_scale, 2.00),
        )
        d_dv_list, d_con_list, d_fwhm_list, d_bis_list = [], [], [], []
        d0_sl = d0_depth[..., sl]
        d1_sl = d1[..., sl]
        d2_sl = d2[..., sl]
        d3_sl = d3_orth[..., sl]

        for lo, hi in depth_edges:
            m_bin = ((tpl_depth >= lo) & (tpl_depth < hi)).to(torch.float64)
            w_bin = w * m_bin

            def _bin_proj(basis_sl: torch.Tensor) -> torch.Tensor:
                num_b = (w_bin * r0_sl * basis_sl).sum(dim=(-2, -1), keepdim=False).unsqueeze(-1)
                den_b = torch.clamp((w_bin * basis_sl * basis_sl).sum(dim=(-2, -1), keepdim=False).unsqueeze(-1), min=1e-18)
                return num_b / den_b

            d_dv_list.append(torch.clamp(_bin_proj(d1_sl), -50.0, 50.0) / 5.0)
            d_con_list.append(_bin_proj(d0_sl) * 10.0)
            d_fwhm_list.append(_bin_proj(d2_sl) * 1e-6)
            d_bis_list.append(_bin_proj(d3_sl) * 1e-9)

        # Explicit high-SNR convective blueshift gradient (v_shallow - v_deep) & deep-core emission fill-in
        v_shallow_minus_deep = 0.5 * (d_dv_list[0] + d_dv_list[1] - d_dv_list[2] - d_dv_list[3])
        core_fill_in = d_con_list[3] - d_con_list[0]

        # Optional SNR-adaptive Wiener gate on depth-stratified features so low-SNR quiet stars
        # don't suffer feature-estimation variance while high-SNR stars (Sun, ESPRESSO) get full signal.
        if self.snr_gate_ref > 0.0:
            snr_t = torch.clamp(epoch_cond[:, 3].to(torch.float64), min=10.0).unsqueeze(-1)
            g_snr = (snr_t * snr_t) / (snr_t * snr_t + self.snr_gate_ref * self.snr_gate_ref)
            d_dv_list = [x * g_snr for x in d_dv_list]
            d_con_list = [x * g_snr for x in d_con_list]
            d_fwhm_list = [x * g_snr for x in d_fwhm_list]
            d_bis_list = [x * g_snr for x in d_bis_list]
            v_shallow_minus_deep = v_shallow_minus_deep * g_snr
            core_fill_in = core_fill_in * g_snr

        # Telemetry (explicitly excluding BERV at col 0 to prevent annual harmonic leaks!)
        ec_phys = torch.stack(
            [
                epoch_cond[:, 1].to(torch.float64) / 3.0,
                epoch_cond[:, 2].to(torch.float64) - 1.2,
                (epoch_cond[:, 3].to(torch.float64) - 250.0) / 100.0,
            ],
            dim=-1,
        )

        feats = torch.cat(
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
            dim=-1,
        ).to(dtype=torch.float32)
        feats = torch.clamp(torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)

        if self.use_teff_conditioning:
            # Automatic spectral-type proxy from frozen template s_0 (centered around solar G2V ~0.12)
            # Hotter F stars -> z_teff < 0; cooler K dwarfs -> z_teff > 0 (100% v_sys & planet invariant!)
            z_teff = torch.clamp((tpl_depth.mean().to(dtype=torch.float32) - 0.12) / 0.05, -2.5, 2.5)
            feats = torch.cat([feats, feats * z_teff], dim=-1)
        return v0, feats

    @staticmethod
    def standardize_star_features(feats: torch.Tensor) -> torch.Tensor:
        """Per-star robust centering (median) so cross-star baseline offsets never leak."""
        if feats.shape[0] <= 1:
            return feats
        med = torch.median(feats, dim=0, keepdim=True).values
        return torch.clamp(feats - med, -10.0, 10.0)

    def predict_from_features(self, v0: torch.Tensor, feats_centered: torch.Tensor) -> dict[str, torch.Tensor]:
        raw_dv = self.linear_head(feats_centered)
        if self.mlp_head is not None:
            raw_dv = raw_dv + self.mlp_head(feats_centered)
        dv_act = raw_dv.squeeze(-1).to(torch.float64)
        # Bound activity correction to +/- 15 m/s for physical safety
        dv_act = 15.0 * torch.tanh(dv_act / 15.0)
        rv_m_s = v0 - dv_act
        return {"rv_m_s": rv_m_s, "v0_m_s": v0, "dv_act_m_s": dv_act}

    def forward(
        self,
        flux_obs: torch.Tensor,
        sigma_flux: torch.Tensor,
        dq_mask: torch.Tensor,
        epoch_cond: torch.Tensor,
        *,
        center_per_star: bool = True,
    ) -> dict[str, torch.Tensor]:
        v0, feats = self.extract_physics_features(flux_obs, sigma_flux, dq_mask, epoch_cond)
        if center_per_star:
            feats = self.standardize_star_features(feats)
        out = self.predict_from_features(v0, feats)
        out["features"] = feats
        return out


# Default indices of the 6 ultra-high-SNR all-order physical observables inside base_dim=45:
# [0]=chrom_rv_slope, [1]=depth_mean, [2]=fwhm_mean, [3]=bis_mean, [40]=v_shallow_minus_deep, [41]=core_fill_in
V9_MOE_CLEAN_IDX: tuple[int, ...] = (0, 1, 2, 3, 40, 41)


def compute_cahk_snr_gate(
    cahk_snr: np.ndarray | None,
    n_epochs: int,
    *,
    snr_ref: float = 50.0,
    slope: float = 6.0,
) -> np.ndarray:
    """Monotonic blue-order Wiener gate ``sigmoid(slope * ln(cahk_snr / snr_ref))`` in ``[0, 1]``.

    Returns ones if ``cahk_snr`` is ``None`` (backward-compatible ungated behavior), and
    zeros on epochs with missing or non-positive blue-order SNR so noisy far-blue
    ``3933/3968 A`` exposures smoothly fall back toward the optical-only moments.
    """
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
    """Instrument-independent fractional Ca II H&K S-index variation: ``(S - S_med) / S_med``.

    When ``cahk_snr`` (blue-order SNR around ``3900-4000 A``) is provided, the fractional
    S-index is modulated by ``compute_cahk_snr_gate`` so low-blue-SNR epochs smoothly roll
    off while high-SNR solar-type epochs (``CaSN >= 60``) retain full leverage.

    Returns zeros if ``s_arr`` is missing, mismatched in length, or has fewer than 3
    finite positive measurements.
    """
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


def fit_empirical_bayes_gain(
    v0_m_s: np.ndarray,
    dv_act_m_s: np.ndarray,
    *,
    bjd: np.ndarray | None = None,
    tau: float = 50.0,
    clip_range: tuple[float, float] = (0.0, 1.5),
    fiber_upgrade_bjd: float = 2457170.0,
) -> float:
    """1-parameter Empirical-Bayes per-star amplitude calibration ``gamma_star``.

    Computes the posterior mean of ``gamma`` under a Gaussian prior centered at the
    zero-shot prediction ``gamma_0 = 1.0`` with shrinkage strength ``tau`` (in ``(m/s)^2``):

        ``gamma_star = clip((<a_c, v0_c> + tau * 1.0) / (<a_c, a_c> + tau), lo, hi)``

    where ``a_c`` is the centered planet-blind activity prediction and ``v0_c`` is the
    5-sigma-clipped (and optionally fiber-aligned) Doppler velocity.
    """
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


class BoundedMoELinearRV(nn.Module):
    """Bounded-Gate Mixture of 3 Spectral-Type Linear Experts [F, G/Sun, K] (NCM-RV v9-moe / v9.5).

    Uses bounded RBF-softmax gating over template line-depth spectral-type proxy ``z_teff``
    and a bounded monotonic ``sigmoid(log_SNR)`` Wiener gate, while remaining strictly linear
    in the global physical observables (6 features in v9-moe; +fractional Ca II H&K S-index
    in v9.5) with +/-5 sigma Winsorization against corrupted frames.
    """

    def __init__(self, n_features: int = 6, n_experts: int = 3) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.n_experts = int(n_experts)
        self.register_buffer("teff_centers", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32))
        self.teff_sigma = 0.75

        self.expert_weights = nn.Parameter(torch.zeros(n_experts, n_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.snr_slope_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.snr_shift = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def gate_weights(self, z_teff: torch.Tensor, snr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = -0.5 * ((z_teff[:, None] - self.teff_centers[None, :]) / self.teff_sigma) ** 2
        probs = F.softmax(logits, dim=-1)
        slope = F.softplus(self.snr_slope_raw)
        log_snr = torch.log(torch.clamp(snr, min=10.0) / 150.0)
        g_snr = torch.sigmoid(slope * (log_snr - self.snr_shift)).unsqueeze(-1)
        w_eff = g_snr * (probs @ self.expert_weights)
        return probs, g_snr, w_eff

    def forward(self, x_norm: torch.Tensor, z_teff: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        _, _, w_eff = self.gate_weights(z_teff, snr)
        x_safe = torch.clamp(x_norm, -5.0, 5.0)
        dv = (w_eff * x_safe).sum(dim=-1) + self.bias
        return dv.to(dtype=torch.float64)

    @torch.no_grad()
    def predict_star(
        self,
        extractor: PhysicsInvariantRVModel,
        f_scale: torch.Tensor,
        flux: np.ndarray,
        sig: np.ndarray,
        dq: np.ndarray,
        ec: np.ndarray,
        tpl: torch.Tensor,
        device: torch.device,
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
    ) -> np.ndarray:
        """Zero-shot RV prediction for one star (100% Doppler-gauge and v_sys invariant).

        When ``bjd`` and ``fiber_upgrade_bjd`` are provided and both pre- and post-upgrade
        segments contain at least ``min_fiber_segment_epochs`` observations, the 6 optical
        line-shape moments are median-centered separately on each segment so instrumental
        LSF/PSF discontinuities (e.g. the May 2015 HARPS fiber upgrade) do not leak into
        ``fwhm_mean`` or ``bis_mean``.
        """
        extractor.eval()
        self.eval()
        extractor.stellar_template.copy_(tpl)
        v0_chunks, f_chunks = [], []
        for i in range(0, flux.shape[0], 32):
            v0_b, f_b = extractor.extract_physics_features(
                torch.from_numpy(flux[i : i + 32]).to(device),
                torch.from_numpy(sig[i : i + 32]).to(device),
                torch.from_numpy(dq[i : i + 32]).to(device),
                torch.from_numpy(ec[i : i + 32]).to(device),
            )
            v0_chunks.append(v0_b)
            f_chunks.append(f_b[:, list(clean_idx)])
        v0_all = torch.cat(v0_chunks, dim=0)
        f6 = torch.cat(f_chunks, dim=0)

        use_split_center = False
        if bjd is not None and fiber_upgrade_bjd is not None:
            bjd_arr = np.asarray(bjd, dtype=np.float64).reshape(-1)
            if bjd_arr.size == f6.shape[0]:
                pre_np = bjd_arr < float(fiber_upgrade_bjd)
                n_pre = int(np.sum(pre_np))
                n_post = int(bjd_arr.size - n_pre)
                if n_pre >= int(min_fiber_segment_epochs) and n_post >= int(min_fiber_segment_epochs):
                    use_split_center = True
                    pre_t = torch.from_numpy(pre_np).to(device)
                    post_t = ~pre_t
                    f6_c = torch.empty_like(f6)
                    f6_c[pre_t] = torch.clamp(f6[pre_t] - torch.median(f6[pre_t], dim=0, keepdim=True).values, -10.0, 10.0)
                    f6_c[post_t] = torch.clamp(f6[post_t] - torch.median(f6[post_t], dim=0, keepdim=True).values, -10.0, 10.0)
        if not use_split_center:
            med6 = torch.median(f6, dim=0, keepdim=True).values
            f6_c = torch.clamp(f6 - med6, -10.0, 10.0)
        if self.n_features == len(clean_idx) + 1:
            cahk_rel = compute_relative_cahk(
                cahk_s_index,
                f6_c.shape[0],
                cahk_snr=cahk_snr,
                cahk_snr_ref=cahk_snr_ref,
                cahk_snr_slope=cahk_snr_slope,
            )
            cahk_t = torch.from_numpy(cahk_rel[:, None]).to(device=device, dtype=torch.float32)
            f_in = torch.cat([f6_c, cahk_t], dim=-1)
        else:
            f_in = f6_c
        z_val = float(np.clip((float((1.0 - tpl).mean().item()) - 0.12) / 0.05, -2.5, 2.5))
        z_t = torch.full((f_in.shape[0],), z_val, device=device, dtype=torch.float32)
        snr_t = torch.from_numpy(np.clip(ec[:, 3], 10.0, 600.0).astype(np.float32)).to(device)
        dv = self(f_in / f_scale.to(device), z_t, snr_t)
        v0_np = v0_all.cpu().numpy()
        dv_np = dv.cpu().numpy()
        if eb_gain_tau is not None:
            gamma = fit_empirical_bayes_gain(
                v0_np,
                dv_np,
                bjd=bjd,
                tau=float(eb_gain_tau),
                fiber_upgrade_bjd=float(fiber_upgrade_bjd) if fiber_upgrade_bjd is not None else 2457170.0,
            )
            return v0_np - gamma * dv_np
        return v0_np - dv_np


# Canonical public alias for PRISM-RV (v9-moe / v9.5 +Ca II H&K)
PRISMRVModel = BoundedMoELinearRV
