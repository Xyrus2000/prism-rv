"""Gate 1: Differentiable 1D ``ln lambda`` spectral forward model & solar-activity simulator.

Implements the physical observation operator mapping a rest-frame stellar spectrum
``s(ln lambda)`` to an observed echelle spectrum ``y(ln lambda, t)``:

    1. Stellar-activity line-shape perturbation ``s_star = s_0 + delta_s_act(t)``
    2. Exact special-relativistic Doppler shift ``v_star(t)`` in ``ln lambda``
       via reflect-padded ``float64`` Fourier phase shift (differentiable w.r.t.
       both spectrum and radial velocity, `< 1 cm/s` numerical bias).
    3. Observatory-frame telluric transmission ``T_tel(ln lambda - BERV/c, t)``.
    4. Smooth multiplicative blaze / continuum envelope ``B(ln lambda, t)``.
    5. 1D Line Spread Function (LSF) convolution ``L(Delta ln lambda)``.
    6. Heteroscedastic photon + readout noise and cosmic-ray / bad-pixel DQ mask.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch.nn import functional as F

from prism_rv.contracts import (
    HARPS_N_SOLAR,
    InstrumentSpec,
    LogLambdaGridSpec,
    velocity_to_dln_lambda,
)


def fourier_doppler_shift_1d(
    flux: torch.Tensor,
    v_m_s: torch.Tensor | float,
    grid: LogLambdaGridSpec,
    *,
    pad: int = 128,
) -> torch.Tensor:
    """Differentiable exact sub-pixel Doppler shift on a uniform ``ln lambda`` grid.

    Positive ``v_m_s`` redshifts features toward larger ``ln lambda`` (rightward).
    Computes the phase factor in ``float64`` to guarantee `< 1 cm/s` closure error.

    Args:
        flux: Tensor of shape ``[L]``, ``[C, L]``, or ``[B, C, L]``.
        v_m_s: Scalar or tensor broadcastable to batch dimension ``[B]`` (m/s).
        grid: Uniform ``LogLambdaGridSpec`` defining ``ln_lambda_step``.
        pad: Reflect padding on each side (must exceed max ``|shift_px|``).
    """
    orig_ndim = flux.ndim
    orig_dtype = flux.dtype
    if orig_ndim == 1:
        x = flux.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 2:
        x = flux.unsqueeze(0)
    elif orig_ndim == 3:
        x = flux
    else:
        raise ValueError(f"expected 1D/2D/3D flux tensor, got shape {tuple(flux.shape)}")

    b, _c, length = x.shape
    if isinstance(v_m_s, torch.Tensor):
        v_t = v_m_s.to(device=x.device, dtype=torch.float64)
        if v_t.ndim == 0:
            v_t = v_t.expand(b)
        elif v_t.shape != (b,):
            v_t = v_t.reshape(b)
    else:
        v_t = torch.full((b,), float(v_m_s), device=x.device, dtype=torch.float64)

    shift_px = velocity_to_dln_lambda(v_t) / float(grid.ln_lambda_step)  # [B], float64
    max_shift = int(math.ceil(float(shift_px.abs().max().item()))) if b > 0 else 0
    eff_pad = min(max(int(pad), max_shift + 32), length - 1)

    x64 = x.to(dtype=torch.float64)
    if eff_pad > 0:
        x_pad = F.pad(x64, (eff_pad, eff_pad), mode="reflect")
    else:
        x_pad = x64

    n_pad = x_pad.shape[-1]
    freqs = torch.fft.rfftfreq(n_pad, d=1.0, device=x.device, dtype=torch.float64)  # [F]
    phase = -2.0 * math.pi * shift_px[:, None, None] * freqs[None, None, :]  # [B, 1, F]
    rot = torch.complex(torch.cos(phase), torch.sin(phase))

    spec = torch.fft.rfft(x_pad, dim=-1)
    shifted_pad = torch.fft.irfft(spec * rot, n=n_pad, dim=-1)
    out = shifted_pad[..., eff_pad : eff_pad + length] if eff_pad > 0 else shifted_pad
    out = out.to(dtype=orig_dtype)

    if orig_ndim == 1:
        return out[0, 0]
    if orig_ndim == 2:
        return out[0]
    return out


def gaussian_lsf_kernel_1d(
    lsf_fwhm_km_s: float,
    delta_v_km_s: float,
    *,
    truncate_sigma: float = 4.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a unit-sum 1D Gaussian LSF convolution kernel in velocity pixels."""
    if lsf_fwhm_km_s <= 0.0:
        return torch.ones(1, device=device, dtype=dtype)
    sigma_px = (lsf_fwhm_km_s / (2.0 * math.sqrt(2.0 * math.log(2.0)))) / delta_v_km_s
    radius = max(1, int(math.ceil(truncate_sigma * sigma_px)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=torch.float64)
    kernel = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    kernel = kernel / kernel.sum()
    return kernel.to(dtype=dtype)


def convolve_lsf_1d(
    flux: torch.Tensor,
    lsf_fwhm_km_s: float,
    grid: LogLambdaGridSpec,
) -> torch.Tensor:
    """Convolve a 1D/2D/3D spectrum with a unit-sum 1D Gaussian LSF."""
    if lsf_fwhm_km_s <= 0.0:
        return flux
    orig_ndim = flux.ndim
    if orig_ndim == 1:
        x = flux.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 2:
        x = flux.unsqueeze(0)
    elif orig_ndim == 3:
        x = flux
    else:
        raise ValueError(f"expected 1D/2D/3D flux tensor, got shape {tuple(flux.shape)}")

    c = x.shape[1]
    kernel = gaussian_lsf_kernel_1d(
        lsf_fwhm_km_s, grid.delta_v_km_s, device=x.device, dtype=x.dtype
    )
    radius = kernel.numel() // 2
    weight = kernel.view(1, 1, -1).expand(c, 1, -1).contiguous()
    x_pad = F.pad(x, (radius, radius), mode="reflect")
    out = F.conv1d(x_pad, weight, groups=c)

    if orig_ndim == 1:
        return out[0, 0]
    if orig_ndim == 2:
        return out[0]
    return out


def forward_observe_spectrum(
    stellar_rest: torch.Tensor,
    grid: LogLambdaGridSpec,
    *,
    rv_m_s: torch.Tensor | float = 0.0,
    berv_km_s: torch.Tensor | float = 0.0,
    telluric_rest: torch.Tensor | None = None,
    blaze: torch.Tensor | None = None,
    lsf_fwhm_km_s: float = 0.0,
    pad: int = 128,
) -> torch.Tensor:
    """Apply the differentiable physical observation operator in the barycentric frame.

    The stellar spectrum is shifted by ``rv_m_s``. Telluric absorption lives in
    the observatory rest frame, so in the barycentric frame it appears shifted by
    ``-berv_km_s * 1e3`` m/s relative to observatory rest.
    """
    shifted_star = fourier_doppler_shift_1d(stellar_rest, rv_m_s, grid, pad=pad)
    if telluric_rest is not None:
        if isinstance(berv_km_s, torch.Tensor):
            tel_shift_m_s = -berv_km_s.to(dtype=torch.float64) * 1e3
        else:
            tel_shift_m_s = -float(berv_km_s) * 1e3
        tel_bary = fourier_doppler_shift_1d(telluric_rest, tel_shift_m_s, grid, pad=pad)
        observed = shifted_star * tel_bary
    else:
        observed = shifted_star

    if blaze is not None:
        observed = observed * blaze

    if lsf_fwhm_km_s > 0.0:
        observed = convolve_lsf_1d(observed, lsf_fwhm_km_s, grid)

    return observed


@dataclass(frozen=True)
class SyntheticSolarConfig:
    """Parameters for generating realistic synthetic HARPS-N-like solar time series."""

    num_pixels: int = 4096
    wave_min_angstrom: float = 5000.0
    wave_max_angstrom: float = 5150.0
    num_stellar_lines: int = 140
    num_telluric_lines: int = 24
    rotation_period_days: float = 25.4
    activity_rv_amp_m_s: float = 1.8
    telluric_depth_scale: float = 0.015
    blaze_tilt_scale: float = 0.03
    snr_mean: float = 250.0
    cosmic_ray_prob: float = 0.0005
    nonlinear_activity: bool = False
    instrument: InstrumentSpec = HARPS_N_SOLAR


def build_synthetic_templates(
    cfg: SyntheticSolarConfig,
    *,
    seed: int = 42,
) -> dict[str, np.ndarray | LogLambdaGridSpec]:
    """Create deterministic high-resolution stellar, activity-sensitivity, and telluric templates."""
    rng = np.random.default_rng(seed)
    grid = LogLambdaGridSpec.from_instrument(
        cfg.instrument,
        wave_min_angstrom=cfg.wave_min_angstrom,
        wave_max_angstrom=cfg.wave_max_angstrom,
        num_pixels=cfg.num_pixels,
    )
    ln_lam = grid.ln_lambda_grid()
    ln_span = ln_lam[-1] - ln_lam[0]

    # Photospheric absorption lines (avoid edges by 5% to keep clean boundary margin)
    margin = 0.05 * ln_span
    centers = rng.uniform(ln_lam[0] + margin, ln_lam[-1] - margin, size=cfg.num_stellar_lines)
    depths = rng.uniform(0.08, 0.72, size=cfg.num_stellar_lines)
    # Line widths ~2.5 - 5.0 km/s (intrinsic solar photosphere)
    sigmas_km_s = rng.uniform(2.2, 4.8, size=cfg.num_stellar_lines)
    sigmas_ln = np.array([velocity_to_dln_lambda(s * 1e3) for s in sigmas_km_s], dtype=np.float64)
    # Line-specific convective blueshift / activity sensitivity (shallow lines vary differently from deep)
    act_sens = rng.normal(0.0, 1.0, size=cfg.num_stellar_lines) * (0.4 + 0.8 * depths)

    tau_star = np.zeros(cfg.num_pixels, dtype=np.float64)
    bisector_mode = np.zeros(cfg.num_pixels, dtype=np.float64)
    depth_mode = np.zeros(cfg.num_pixels, dtype=np.float64)

    for c0, d0, s0, a0 in zip(centers, depths, sigmas_ln, act_sens):
        z = (ln_lam - c0) / s0
        g = np.exp(-0.5 * z * z)
        tau_star += d0 * g
        # Asymmetric 3rd Hermite-like bisector distortion (mimics convective blueshift & spots)
        bisector_mode += a0 * d0 * (z * (z * z - 3.0) / 6.0) * g
        # Symmetric depth/width breathing (mimics facular temperature contrast)
        depth_mode += a0 * d0 * (z * z - 1.0) * g

    stellar_rest = np.exp(-tau_star)
    # Normalize activity basis modes to unit RMS
    bisector_mode /= max(float(np.std(bisector_mode)), 1e-12)
    depth_mode /= max(float(np.std(depth_mode)), 1e-12)

    # Telluric absorption template (narrower lines in observatory frame)
    tel_centers = rng.uniform(ln_lam[0] + margin, ln_lam[-1] - margin, size=cfg.num_telluric_lines)
    tel_depths = rng.uniform(0.03, 0.35, size=cfg.num_telluric_lines) * (cfg.telluric_depth_scale / 0.12)
    tel_sigmas_ln = np.array(
        [velocity_to_dln_lambda(s * 1e3) for s in rng.uniform(1.1, 2.0, size=cfg.num_telluric_lines)],
        dtype=np.float64,
    )
    tau_tel = np.zeros(cfg.num_pixels, dtype=np.float64)
    for c0, d0, s0 in zip(tel_centers, tel_depths, tel_sigmas_ln):
        z = (ln_lam - c0) / s0
        tau_tel += d0 * np.exp(-0.5 * z * z)
    telluric_rest = np.exp(-tau_tel)

    return {
        "grid": grid,
        "stellar_rest": stellar_rest.astype(np.float64),
        "bisector_mode": bisector_mode.astype(np.float64),
        "depth_mode": depth_mode.astype(np.float64),
        "telluric_rest": telluric_rest.astype(np.float64),
    }


def simulate_solar_epochs(
    bjd: np.ndarray,
    cfg: SyntheticSolarConfig | None = None,
    *,
    injected_rv_m_s: np.ndarray | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray | LogLambdaGridSpec]:
    """Simulate a realistic multi-epoch HARPS-N-like solar spectral time series.

    Returns ``float32`` flux/sigma/dq/clean arrays and ``float64`` BJD/BERV/RV/ln_lambda
    arrays conforming strictly to :class:`rv.contracts.DatasetContract`.
    """
    cfg = cfg or SyntheticSolarConfig()
    templates = build_synthetic_templates(cfg, seed=seed)
    grid: LogLambdaGridSpec = templates["grid"]  # type: ignore[assignment]
    stellar_rest = torch.from_numpy(templates["stellar_rest"])  # float64
    bisector_mode = torch.from_numpy(templates["bisector_mode"])
    depth_mode = torch.from_numpy(templates["depth_mode"])
    telluric_rest = torch.from_numpy(templates["telluric_rest"])

    bjd64 = np.asarray(bjd, dtype=np.float64).reshape(-1)
    n_epochs = bjd64.size
    rng = np.random.default_rng(seed + 101)

    t0 = float(bjd64[0])
    dt = bjd64 - t0
    # Realistic Earth-orbit BERV (~±28 km/s annual sinusoid)
    berv_km_s = 28.0 * np.sin(2.0 * np.pi * dt / 365.25 + 0.4)
    airmass = 1.05 + 0.35 * np.abs(np.sin(2.0 * np.pi * dt / 1.0 + rng.uniform(0, 2 * np.pi, n_epochs)))
    lsf_fwhm_km_s = np.full(n_epochs, cfg.instrument.default_lsf_fwhm_km_s, dtype=np.float64)

    # Quasi-periodic solar rotation activity signals (P_rot and P_rot/2)
    phase_rot = 2.0 * np.pi * dt / cfg.rotation_period_days
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * dt / 180.0 + 0.7)
    act_asym = env * (np.sin(phase_rot) + 0.45 * np.cos(2.0 * phase_rot + 0.5))
    act_sym = env * (np.cos(phase_rot - 0.3) + 0.3 * np.sin(2.0 * phase_rot))

    # Optional realistic non-linear multi-spot / differential-rotation + variable-PWV regime
    if cfg.nonlinear_activity:
        phase_rot2 = 2.0 * np.pi * dt / (cfg.rotation_period_days * 1.095)
        env2 = 0.60 + 0.40 * np.cos(2.0 * np.pi * dt / 135.0 - 0.4)
        spot_2 = env2 * np.sin(phase_rot2 + 0.9)
        # Non-linear center-to-limb convective blueshift & saturation
        act_asym = act_asym + 0.65 * np.tanh(1.4 * spot_2) + 0.30 * (act_sym * act_asym)
        act_sym = act_sym + 0.55 * (spot_2**2 - 0.5)
        # Variable precipitable water vapor (PWV) independent of airmass
        pwv_scale = np.exp(0.35 * np.sin(2.0 * np.pi * dt / 365.25 - 1.1) + rng.normal(0.0, 0.25, n_epochs))
        # Extra granulation / p-mode red-noise micro-jitter on line shapes
        gran_mode = torch.roll(bisector_mode, shifts=3, dims=0)
        gran_amp = rng.normal(0.0, 0.35, n_epochs)
    else:
        pwv_scale = np.ones(n_epochs, dtype=np.float64)
        gran_mode = None
        gran_amp = np.zeros(n_epochs, dtype=np.float64)

    # Calibrate bisector perturbation amplitude to induce ~activity_rv_amp_m_s apparent RV
    asym_scale = 0.0018 * (cfg.activity_rv_amp_m_s / 1.8)
    sym_scale = 0.0015 * (cfg.activity_rv_amp_m_s / 1.8)

    rv_true = np.zeros(n_epochs, dtype=np.float64) if injected_rv_m_s is None else np.asarray(injected_rv_m_s, dtype=np.float64)
    if rv_true.shape != (n_epochs,):
        raise ValueError(f"injected_rv_m_s must have shape ({n_epochs},), got {rv_true.shape}")

    x_coord = torch.linspace(-1.0, 1.0, cfg.num_pixels, dtype=torch.float64)
    flux_obs = np.empty((n_epochs, 1, cfg.num_pixels), dtype=np.float32)
    flux_clean = np.empty((n_epochs, 1, cfg.num_pixels), dtype=np.float32)
    sigma_flux = np.empty((n_epochs, 1, cfg.num_pixels), dtype=np.float32)
    dq_mask = np.ones((n_epochs, 1, cfg.num_pixels), dtype=np.float32)
    order_snr = np.empty(n_epochs, dtype=np.float64)

    for i in range(n_epochs):
        # Clean planetary-shifted spectrum (no activity, no tellurics, unit blaze)
        clean_i = forward_observe_spectrum(
            stellar_rest,
            grid,
            rv_m_s=float(rv_true[i]),
            lsf_fwhm_km_s=float(lsf_fwhm_km_s[i]),
        )

        # Activity-perturbed stellar spectrum
        pert_i = (
            float(act_asym[i] * asym_scale) * bisector_mode
            + float(act_sym[i] * sym_scale) * depth_mode
        )
        if gran_mode is not None:
            pert_i = pert_i + float(gran_amp[i] * asym_scale) * gran_mode
        star_i = torch.clamp(stellar_rest + pert_i, min=0.01, max=1.2)
        # Airmass & PWV-scaled telluric transmission: T = T_0^(airmass * pwv)
        tel_i = torch.pow(torch.clamp(telluric_rest, min=1e-4, max=1.0), float(airmass[i] * pwv_scale[i]))
        # Smooth low-order blaze tilt + curvature
        c1 = float(rng.normal(0.0, cfg.blaze_tilt_scale))
        c2 = float(rng.normal(0.0, cfg.blaze_tilt_scale * 0.5))
        blaze_i = 1.0 + c1 * x_coord + c2 * (x_coord * x_coord - 1.0 / 3.0)

        obs_noiseless = forward_observe_spectrum(
            star_i,
            grid,
            rv_m_s=float(rv_true[i]),
            berv_km_s=float(berv_km_s[i]),
            telluric_rest=tel_i,
            blaze=blaze_i,
            lsf_fwhm_km_s=float(lsf_fwhm_km_s[i]),
        )

        snr_i = float(np.clip(rng.normal(cfg.snr_mean, cfg.snr_mean * 0.12), 80.0, 500.0))
        order_snr[i] = snr_i
        obs_np = obs_noiseless.numpy()
        # Heteroscedastic photon + readout noise
        sig_np = np.sqrt(np.maximum(obs_np, 0.05) / (snr_i**2) + (0.2 / snr_i) ** 2)
        noisy_np = obs_np + rng.normal(0.0, sig_np)

        # Sparse cosmic rays / bad pixels flagged in dq_mask (0 = bad, 1 = good)
        cr = rng.random(cfg.num_pixels) < cfg.cosmic_ray_prob
        if np.any(cr):
            noisy_np[cr] += rng.uniform(0.3, 2.5, size=int(np.sum(cr)))
            dq_mask[i, 0, cr] = 0.0

        flux_obs[i, 0] = noisy_np.astype(np.float32)
        flux_clean[i, 0] = clean_i.numpy().astype(np.float32)
        sigma_flux[i, 0] = sig_np.astype(np.float32)

    return {
        "grid": grid,
        "ln_lambda": grid.ln_lambda_grid(),
        "bjd": bjd64,
        "berv_km_s": berv_km_s.astype(np.float64),
        "lsf_fwhm_km_s": lsf_fwhm_km_s,
        "airmass": airmass.astype(np.float64),
        "order_snr": order_snr,
        "rv_true_m_s": rv_true.astype(np.float64),
        "flux_obs": flux_obs,
        "flux_clean": flux_clean,
        "sigma_flux": sigma_flux,
        "dq_mask": dq_mask,
        "stellar_template": templates["stellar_rest"].astype(np.float32),
    }
