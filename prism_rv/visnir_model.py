"""PRISM-RV-VISNIR: Red-optical & NIR cool-star / M-dwarf RV activity model (27 params).

Designed for CARMENES (VIS 5200-9600 A & NIR 9600-17100 A) and red-optical/NIR
echelle spectrographs targeting late-K and M dwarfs.

Uses the exact same Doppler-gauge-invariant and systemic-velocity-invariant
``PhysicsInvariantRVModel`` backbone (6 closed-form photospheric & Zeeman-sensitive
line-shape moments: ``chrom_rv_slope``, ``depth_mean``, ``fwhm_mean``, ``bis_mean``,
``v_shallow_minus_deep``, ``core_fill_in``) augmented with two red-optical
chromospheric indicators (fractional ``H-alpha`` and ``Ca II IRT`` variation,
gracefully zeroing out on NIR-only inputs) routed through a Bounded RBF-Softmax
Mixture of 3 Cool-Star Experts (``[Early-M/Late-K, Mid-M, Late-M]``) modulated by
a monotonic ``sigmoid(log SNR)`` Wiener gate.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from prism_rv.model import (
    PhysicsInvariantRVModel,
    V9_MOE_CLEAN_IDX,
    fit_empirical_bayes_gain,
)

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


def compute_relative_index(
    idx_arr: np.ndarray | None,
    n_epochs: int,
    ref_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Instrument-independent fractional chromospheric index variation: ``(I - I_med) / I_med``.

    Returns zeros when ``idx_arr`` is missing (e.g., CARMENES NIR-only spectra) or
    has fewer than 3 finite positive measurements.
    """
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


class PRISMRVVisNIRModel(nn.Module):
    """27-parameter Bounded-Gate Mixture of 3 Cool-Star Linear Experts for CARMENES VIS/NIR."""

    def __init__(self, n_features: int = 8, n_experts: int = 3) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.n_experts = int(n_experts)
        # Cool-star routing centers over template absorption/molecular-band depth proxy z_cool
        self.register_buffer("cool_centers", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32))
        self.cool_sigma = 0.75

        self.expert_weights = nn.Parameter(torch.zeros(n_experts, n_features, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.snr_slope_raw = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.snr_shift = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def gate_weights(self, z_cool: torch.Tensor, snr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Soft-route the star across 3 cool-star experts ([Early-M/Late-K, Mid-M, Late-M])
        # based on template absorption depth (z_cool), then multiply by a monotonic
        # Wiener-like SNR gate (0..1) so noisy low-SNR epochs get conservative corrections
        # instead of amplifying measurement noise.
        logits = -0.5 * ((z_cool[:, None] - self.cool_centers[None, :]) / self.cool_sigma) ** 2
        probs = F.softmax(logits, dim=-1)
        slope = F.softplus(self.snr_slope_raw)
        log_snr = torch.log(torch.clamp(snr, min=10.0) / 80.0)
        g_snr = torch.sigmoid(slope * (log_snr - self.snr_shift)).unsqueeze(-1)
        w_eff = g_snr * (probs @ self.expert_weights)
        return probs, g_snr, w_eff

    def forward(self, x_norm: torch.Tensor, z_cool: torch.Tensor, snr: torch.Tensor) -> torch.Tensor:
        _, _, w_eff = self.gate_weights(z_cool, snr)
        x_safe = torch.clamp(x_norm, -5.0, 5.0)
        dv = (w_eff * x_safe).sum(dim=-1) + self.bias
        return dv.to(dtype=torch.float64)

    @staticmethod
    def template_coolness_proxy(tpl: torch.Tensor) -> float:
        """Dimensionless M-dwarf spectral-type / molecular-band proxy from template absorption."""
        mean_abs = float((1.0 - tpl).mean().item())
        return float(np.clip((mean_abs - 0.22) / 0.10, -2.5, 2.5))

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
        halpha_index: np.ndarray | None = None,
        caii_irt_index: np.ndarray | None = None,
        rv_drift_m_s: np.ndarray | None = None,
        eb_gain_tau: float | None = None,
    ) -> np.ndarray:
        """Zero-shot VIS/NIR RV prediction for one cool star (100% Doppler-gauge & v_sys invariant)."""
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
        f6_c = torch.clamp(f6 - torch.median(f6, dim=0, keepdim=True).values, -10.0, 10.0)

        n_ep = f6_c.shape[0]
        ha_rel = compute_relative_index(halpha_index, n_ep)
        irt_rel = compute_relative_index(caii_irt_index, n_ep)
        chrom_t = torch.from_numpy(np.stack([ha_rel, irt_rel], axis=-1)).to(device=device, dtype=torch.float32)
        f_in = torch.cat([f6_c, chrom_t], dim=-1) if self.n_features == len(clean_idx) + 2 else f6_c

        z_val = self.template_coolness_proxy(tpl)
        z_t = torch.full((n_ep,), z_val, device=device, dtype=torch.float32)
        snr_t = torch.from_numpy(np.clip(ec[:, 3], 10.0, 400.0).astype(np.float32)).to(device)
        dv = self(f_in / f_scale.to(device), z_t, snr_t)

        # Subtract CARMENES Fabry-Perot instrumental wavelength drift (m/s) measured
        # simultaneously on the calibration fiber, before subtracting stellar activity dv.
        v0_np = v0_all.cpu().numpy()
        if rv_drift_m_s is not None:
            drift = np.asarray(rv_drift_m_s, dtype=np.float64).reshape(-1)
            if drift.size == v0_np.size:
                v0_np = v0_np - np.where(np.isfinite(drift), drift, 0.0)
        dv_np = dv.cpu().numpy()
        # Optional 1-parameter Empirical-Bayes gain (gamma_star) shrinks toward 1.0 (zero-shot)
        # when activity variance is small, or rescales globally if a star is unusually active.
        if eb_gain_tau is not None:
            gamma = fit_empirical_bayes_gain(v0_np, dv_np, tau=float(eb_gain_tau))
            return v0_np - gamma * dv_np
        return v0_np - dv_np
