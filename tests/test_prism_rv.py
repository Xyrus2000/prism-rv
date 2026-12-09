"""Unit tests for PRISM-RV (v9.5 +Ca II H&K and v9-moe fallback)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from prism_rv import (
    BoundedMoELinearRV,
    CORALIE,
    ESPRESSO,
    HARPS,
    HARPS_N_SOLAR,
    LogLambdaGridSpec,
    PRISMRVModel,
    PhysicsInvariantRVModel,
    SpectrographDataset,
    TemplateMatchingBaseline,
    V9_MOE_CLEAN_IDX,
    chromatic_consistency,
    compute_cahk_snr_gate,
    compute_relative_cahk,
    fit_empirical_bayes_gain,
    fit_multi_output_gp,
    fit_stage2_models,
    fourier_doppler_shift_1d,
    fuse_multi_spectrograph_star,
    multi_instrument_gls,
    nightly_bin_rv,
    qp_gp_kernel_and_derivatives,
    split_half_phase_coherence,
)
from prism_rv.metrics import compute_gls_periodogram, compute_window_function
from prism_rv.preprocess import (
    compute_template,
    compute_two_pass_template,
    select_clean_template_epochs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_template(n_orders: int = 4, length: int = 1024) -> torch.Tensor:
    x = torch.linspace(0.0, 1.0, length)
    tpl = torch.ones(n_orders, length, dtype=torch.float32)
    for o in range(n_orders):
        for c in (0.2, 0.35, 0.5, 0.65, 0.8):
            center = c + 0.01 * o
            tpl[o] -= 0.45 * torch.exp(-0.5 * ((x - center) / 0.008) ** 2)
    return tpl


def test_doppler_gauge_and_berv_invariance() -> None:
    torch.manual_seed(0)
    grid = LogLambdaGridSpec.from_instrument(HARPS_N_SOLAR, num_pixels=1024)
    tpl = _synthetic_template(n_orders=4, length=1024)
    model = PhysicsInvariantRVModel(grid, tpl, num_orders=4, edge_trim=64, hidden_dim=16, dropout=0.0)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(0.0, 0.2)
    model.eval()

    b = 6
    base_rv = torch.linspace(-10.0, 10.0, b, dtype=torch.float64)
    flux = fourier_doppler_shift_1d(tpl.unsqueeze(0).expand(b, -1, -1), base_rv, grid)
    sig = torch.full_like(flux, 0.005)
    dq = torch.ones_like(flux)
    ec1 = torch.tensor([[+25.0, 3.0, 1.2, 250.0]] * b, dtype=torch.float32)
    ec2 = torch.tensor([[-25.0, 3.0, 1.2, 250.0]] * b, dtype=torch.float32)

    with torch.no_grad():
        out1 = model(flux, sig, dq, ec1)
        out2 = model(flux, sig, dq, ec2)
        assert torch.allclose(out1["rv_m_s"], out2["rv_m_s"], atol=1e-6)

        dv_inj = 15.0
        out_sh = model(fourier_doppler_shift_1d(flux, dv_inj, grid), sig, dq, ec1)
        err = (out_sh["rv_m_s"] - out1["rv_m_s"] - dv_inj).abs().max().item()
        assert err < 0.05, f"Doppler-gauge invariance violated: max error = {err:.4f} m/s"


def test_prism_rv_v95_cahk_and_fallback() -> None:
    torch.manual_seed(2)
    n_orders = 4
    grid = LogLambdaGridSpec.from_instrument(HARPS_N_SOLAR, num_pixels=1024)
    tpl = _synthetic_template(n_orders=n_orders, length=1024)
    extractor = PhysicsInvariantRVModel(
        grid, tpl, num_orders=n_orders, edge_trim=64, hidden_dim=0, use_teff_conditioning=False, snr_gate_ref=0.0
    ).eval()

    clean_idx_4 = (0, 1, 2, 3, 40 - 11, 41 - 11)
    moe7 = PRISMRVModel(n_features=7, n_experts=3).eval()
    assert isinstance(moe7, BoundedMoELinearRV)
    assert sum(p.numel() for p in moe7.parameters()) == 24
    with torch.no_grad():
        moe7.expert_weights.normal_(0.0, 0.3)
        moe7.expert_weights[:, 6] = 0.75
    f_scale = torch.ones(1, 7, dtype=torch.float32)

    b = 6
    base_rv = torch.linspace(-6.0, 6.0, b, dtype=torch.float64)
    flux = fourier_doppler_shift_1d(tpl.unsqueeze(0).expand(b, -1, -1), base_rv, grid)
    flux_np = flux.numpy()
    sig_np = np.full_like(flux_np, 0.005)
    dq_np = np.ones_like(flux_np)
    ec_np = np.array([[+15.0, 3.0, 1.2, 220.0]] * b, dtype=np.float32)
    cahk = np.array([0.16, 0.17, 0.18, 0.20, 0.22, np.nan], dtype=np.float64)

    rel = compute_relative_cahk(cahk, b)
    assert rel.shape == (b,) and np.isfinite(rel).all() and rel[-1] == 0.0
    assert np.all(compute_relative_cahk(None, b) == 0.0)

    device = torch.device("cpu")
    rv_with = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device, clean_idx=clean_idx_4, cahk_s_index=cahk
    )
    rv_none = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device, clean_idx=clean_idx_4, cahk_s_index=None
    )
    assert np.isfinite(rv_with).all() and np.isfinite(rv_none).all()
    assert not np.allclose(rv_with, rv_none)

    dv_inj = 9.5
    flux_sh_np = fourier_doppler_shift_1d(flux, dv_inj, grid).numpy()
    rv_sh = moe7.predict_star(
        extractor, f_scale, flux_sh_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device, clean_idx=clean_idx_4, cahk_s_index=cahk
    )
    assert float(np.max(np.abs(rv_sh - rv_with - dv_inj))) < 0.05

    # Blue-order Ca II H&K SNR gate: high blue SNR preserves full signal; low blue SNR rolls off to optical-only
    gate_none = compute_cahk_snr_gate(None, b)
    assert np.all(gate_none == 1.0)
    gate_vals = compute_cahk_snr_gate(np.array([np.nan, 0.0, 20.0, 50.0, 100.0, 250.0]), b)
    assert gate_vals[0] == 0.0 and gate_vals[1] == 0.0
    assert gate_vals[2] < 0.01 and abs(gate_vals[3] - 0.5) < 1e-5 and gate_vals[4] > 0.98 and gate_vals[5] > 0.999

    rv_hi_blue = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=np.full(b, 250.0),
    )
    rv_lo_blue = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=np.full(b, 15.0),
    )
    assert np.allclose(rv_hi_blue, rv_with, atol=1e-3)
    assert np.allclose(rv_lo_blue, rv_none, atol=5e-3)
    rv_lo_sh = moe7.predict_star(
        extractor, f_scale, flux_sh_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=np.full(b, 45.0),
    )
    rv_mid_blue = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=np.full(b, 45.0),
    )
    assert float(np.max(np.abs(rv_lo_sh - rv_mid_blue - dv_inj))) < 0.05

    # Pre-/post-2015 fiber-upgrade segment centering preserves Doppler-gauge invariance
    bjd_split = np.array([2456000.0, 2456100.0, 2456200.0, 2458000.0, 2458100.0, 2458200.0], dtype=np.float64)
    rv_split = moe7.predict_star(
        extractor, f_scale, flux_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, bjd=bjd_split, min_fiber_segment_epochs=3,
    )
    rv_split_sh = moe7.predict_star(
        extractor, f_scale, flux_sh_np, sig_np, dq_np, ec_np, tpl.unsqueeze(0), device,
        clean_idx=clean_idx_4, cahk_s_index=cahk, bjd=bjd_split, min_fiber_segment_epochs=3,
    )
    assert float(np.max(np.abs(rv_split_sh - rv_split - dv_inj))) < 0.05

    # Empirical-Bayes per-star gain shrinks toward 1.0 for large tau and scales cleanly for strong signal
    rng = np.random.default_rng(7)
    a_syn = rng.normal(0.0, 2.0, size=60)
    v0_syn = 1.4 * a_syn + rng.normal(0.0, 0.3, size=60)
    g_strong = fit_empirical_bayes_gain(v0_syn, a_syn, tau=10.0)
    g_prior = fit_empirical_bayes_gain(v0_syn, a_syn, tau=1e9)
    assert 1.25 < g_strong <= 1.5 and abs(g_prior - 1.0) < 1e-3


def test_bundled_checkpoints_load_and_predict() -> None:
    ckpt_95 = REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.pt"
    ckpt_90 = REPO_ROOT / "checkpoints" / "prism_rv_v9_moe.pt"
    assert ckpt_95.exists() and ckpt_90.exists()

    s95 = torch.load(ckpt_95, map_location="cpu", weights_only=True)
    assert s95["uses_cahk"] is True and tuple(s95["f_scale"].shape) == (1, 7)
    m95 = PRISMRVModel(n_features=7, n_experts=3).eval()
    m95.load_state_dict(s95["moe"], strict=True)
    assert sum(p.numel() for p in m95.parameters()) == 24

    s90 = torch.load(ckpt_90, map_location="cpu", weights_only=True)
    assert tuple(s90["f_scale"].shape) == (1, 6)
    m90 = PRISMRVModel(n_features=6, n_experts=3).eval()
    m90.load_state_dict(s90["moe"], strict=True)
    assert sum(p.numel() for p in m90.parameters()) == 21
    assert tuple(int(i) for i in s95["clean_idx"]) == V9_MOE_CLEAN_IDX


def test_serval_and_gls_sanity() -> None:
    grid = LogLambdaGridSpec.from_instrument(HARPS, num_pixels=1024)
    tpl = _synthetic_template(n_orders=2, length=1024)
    t = np.linspace(0.0, 200.0, 40)
    rv_true = 6.0 * np.sin(2.0 * np.pi * t / 25.0)
    flux = fourier_doppler_shift_1d(tpl.unsqueeze(0).expand(t.size, -1, -1), torch.from_numpy(rv_true), grid).numpy()
    sig = np.full_like(flux, 0.005)
    dq = np.ones_like(flux)

    rv_hat, _ = TemplateMatchingBaseline(grid).fit(flux, dq).predict(flux, sig, dq)
    assert float(np.std(rv_hat - rv_true)) < 0.05

    gls = compute_gls_periodogram(t, rv_hat, min_period_days=5.0, max_period_days=100.0, n_freqs=2000)
    assert abs(float(gls["best_period_days"]) - 25.0) < 0.5
    assert float(gls["fap"]) < 1e-6


def test_stage2_gp_vetting_distinguishes_planet_from_activity() -> None:
    rng = np.random.default_rng(42)
    # 55 nights over 1,200 days with a coherent 37 d planet (K = 5.5 m/s)
    t_raw = np.sort(rng.uniform(0.0, 1200.0, size=55))
    # Add two same-night pairs to verify nightly_bin_rv
    t_dup = np.concatenate([t_raw, t_raw[:2] + 0.05])
    rv_pl = 5.5 * np.cos(2.0 * np.pi * t_dup / 37.0) + rng.normal(0.0, 0.8, size=t_dup.size)

    t_n, y_n, e_n = nightly_bin_rv(t_dup, rv_pl, bin_days=0.3)
    assert t_n.size == 55

    res = fit_stage2_models(t_n, y_n, e_n, candidate_period_days=37.0)
    assert res["keplerian_circular"]["delta_bic_vs_null"] < -30.0
    assert res["delta_bic_keplerian_vs_gp"] < 0.0, "Coherent planet should beat pure QP-GP by BIC"
    assert abs(res["keplerian_circular"]["period_days"] - 37.0) < 0.5
    assert abs(res["keplerian_circular"]["k_m_s"] - 5.5) < 0.8

    coh = split_half_phase_coherence(t_n, y_n, 37.0)
    assert coh["delta_phase_deg"] < 20.0

    chrom = chromatic_consistency(t_n, y_n, y_n + rng.normal(0.0, 0.3, size=t_n.size), 37.0)
    assert 0.8 <= chrom["k_ratio_blue_over_red"] <= 1.25 and chrom["delta_phase_deg"] < 15.0


def test_multi_spectrograph_fusion_and_offset_gls() -> None:
    rng = np.random.default_rng(123)
    # 1. Exact per-instrument offset marginalization in multi_instrument_gls
    t_h = np.sort(rng.uniform(2455000.0, 2457000.0, size=35))
    t_e = np.sort(rng.uniform(2458500.0, 2460000.0, size=25))
    t_all = np.concatenate([t_h, t_e])
    inst = np.array(["HARPS"] * t_h.size + ["ESPRESSO"] * t_e.size, dtype=object)
    # Inject a 42.5 d, K=4.0 m/s planet plus a massive +450 m/s zero-point jump on ESPRESSO
    rv_true = 4.0 * np.cos(2.0 * np.pi * (t_all - t_all[0]) / 42.5)
    rv_obs = rv_true + np.where(inst == "ESPRESSO", 450.0, -120.0) + rng.normal(0.0, 0.4, size=t_all.size)
    gls = multi_instrument_gls(t_all, rv_obs, inst, min_period_days=5.0, max_period_days=200.0, n_freqs=4000)
    assert abs(gls["best_period_days"] - 42.5) < 0.2
    assert abs(gls["k_hat_m_s"] - 4.0) < 0.3
    assert gls["fap"] < 1e-8
    assert abs((gls["offsets_m_s"]["ESPRESSO"] - gls["offsets_m_s"]["HARPS"]) - 570.0) < 1.0

    # 2. End-to-end fuse_multi_spectrograph_star across HARPS + ESPRESSO (different grids, 0% planet absorption)
    g_h = LogLambdaGridSpec.from_instrument(HARPS, num_pixels=1024)
    g_e = LogLambdaGridSpec.from_instrument(ESPRESSO, num_pixels=1024)
    assert CORALIE.resolving_power == 60_000.0 and ESPRESSO.resolving_power == 140_000.0
    tpl_h = _synthetic_template(n_orders=4, length=1024)
    tpl_e = _synthetic_template(n_orders=4, length=1024)
    t1 = np.linspace(2456000.0, 2456100.0, 10)
    t2 = np.linspace(2459000.0, 2459100.0, 8)
    rv1 = 5.0 * np.sin(2.0 * np.pi * (t1 - t1[0]) / 19.0)
    rv2 = 5.0 * np.sin(2.0 * np.pi * (t2 - t1[0]) / 19.0) + 12.0  # arbitrary +12 m/s ESPRESSO offset
    f1 = fourier_doppler_shift_1d(tpl_h.unsqueeze(0).expand(t1.size, -1, -1), torch.from_numpy(rv1), g_h).numpy()
    f2 = fourier_doppler_shift_1d(tpl_e.unsqueeze(0).expand(t2.size, -1, -1), torch.from_numpy(rv2), g_e).numpy()

    ds_h = SpectrographDataset(
        instrument="HARPS", grid=g_h, bjd=t1, flux=f1,
        sigma_flux=np.full_like(f1, 0.005), dq_mask=np.ones_like(f1),
        epoch_cond=np.array([[10.0, 2.6, 1.2, 180.0]] * t1.size, dtype=np.float32),
        cahk_s_index=np.linspace(0.16, 0.19, t1.size),
        cahk_snr=np.full(t1.size, 65.0),
    )
    ds_e = SpectrographDataset(
        instrument="ESPRESSO", grid=g_e, bjd=t2, flux=f2,
        sigma_flux=np.full_like(f2, 0.003), dq_mask=np.ones_like(f2),
        epoch_cond=np.array([[-12.0, 2.1, 1.1, 260.0]] * t2.size, dtype=np.float32),
        cahk_s_index=None,  # tests automatic fallback to optical-only v9-moe!
    )
    moe7 = PRISMRVModel(n_features=7, n_experts=3).eval()
    moe6 = PRISMRVModel(n_features=6, n_experts=3).eval()
    clean_4 = (0, 1, 2, 3, 40 - 11, 41 - 11)
    fused = fuse_multi_spectrograph_star(
        [ds_h, ds_e], moe7, torch.ones(1, 7), torch.device("cpu"),
        clean_idx=clean_4, fallback_moe=moe6, fallback_f_scale=torch.ones(1, 6), fallback_clean_idx=clean_4,
    )
    assert fused.bjd.size == t1.size + t2.size
    assert fused.per_instrument["HARPS"]["mode_used"] == "v9.5 (+CaHK)"
    assert fused.per_instrument["ESPRESSO"]["mode_used"] == "v9-moe (fallback)"
    g_fused = multi_instrument_gls(
        fused.bjd, fused.rv_m_s, fused.instrument_labels, rv_err_m_s=fused.rv_err_m_s,
        min_period_days=5.0, max_period_days=100.0, n_freqs=4000,
    )
    assert abs(g_fused["best_period_days"] - 19.0) < 0.2
    assert abs(g_fused["k_hat_m_s"] - 5.0) < 0.2


def test_multi_output_gp_recovers_planet_under_quadrature_activity() -> None:
    # 1. Verify exact analytical QP-GP kernel derivatives against central finite differences
    t_chk = np.linspace(0.0, 20.0, 12)
    dt = t_chk[:, None] - t_chk[None, :]
    k00, k01, k10, k11 = qp_gp_kernel_and_derivatives(dt, lengthscale=45.0, p_rot=25.0, gamma=1.8)
    eps = 1e-5
    kp, _, _, _ = qp_gp_kernel_and_derivatives(dt + eps, lengthscale=45.0, p_rot=25.0, gamma=1.8)
    km, _, _, _ = qp_gp_kernel_and_derivatives(dt - eps, lengthscale=45.0, p_rot=25.0, gamma=1.8)
    dk_fd = (kp - km) / (2.0 * eps)
    d2k_fd = (kp - 2.0 * k00 + km) / (eps * eps)
    assert np.allclose(k10, dk_fd, atol=1e-6)
    assert np.allclose(k01, -dk_fd, atol=1e-6)
    assert np.allclose(k11, -d2k_fd, atol=1e-4)

    # 2. Synthetic multi-instrument star: strong G(t) + dG/dt(t) rotational spot activity + 11.4 d planet
    rng = np.random.default_rng(77)
    t = np.sort(rng.uniform(0.0, 180.0, size=60))
    inst = np.where(t < 90.0, "HARPS", "ESPRESSO")
    # Smooth rotational magnetic flux G(t) and its exact derivative dG/dt(t)
    w_rot = 2.0 * np.pi / 26.0
    env = np.exp(-0.5 * ((t - 90.0) / 80.0) ** 2)
    G = env * np.sin(w_rot * t)
    dG_dt = env * (w_rot * np.cos(w_rot * t) - ((t - 90.0) / (80.0 ** 2)) * np.sin(w_rot * t))

    act_obs = 2.5 * G + np.where(inst == "ESPRESSO", 10.0, 0.0) + rng.normal(0.0, 0.25, size=t.size)
    rv_planet = 3.5 * np.cos(2.0 * np.pi * t / 11.4)
    v0_obs = (
        3.0 * G + 12.0 * dG_dt + rv_planet
        + np.where(inst == "ESPRESSO", 200.0, -50.0)
        + rng.normal(0.0, 0.35, size=t.size)
    )

    res = fit_multi_output_gp(
        t, v0_obs, act_obs,
        rv_err_m_s=np.full(t.size, 0.35),
        act_err_m_s=np.full(t.size, 0.25),
        instrument_labels=inst,
        candidate_period_days=11.4,
        p_rot_grid_days=(26.0,),
    )
    pl = res["planet_plus_mogp"]
    assert pl["delta_bic_vs_activity"] < -30.0
    assert abs(pl["period_days"] - 11.4) < 0.2
    assert abs(pl["k_m_s"] - 3.5) < 0.4
    assert pl["resid_rms_m_s"] < 1.0


def test_two_pass_template_and_epoch_outlier_masking() -> None:
    grid = LogLambdaGridSpec.from_instrument(HARPS, wave_min_angstrom=5000.0, wave_max_angstrom=5050.0, num_pixels=4096)
    x = np.linspace(-1.0, 1.0, grid.num_pixels)
    # Build sharp HARPS-resolution multi-line stellar spectrum (~1.6 px sigma, ~3.8 px FWHM)
    centers = np.linspace(-0.8, 0.8, 12)
    tpl_true = np.ones(grid.num_pixels, dtype=np.float32)
    for c in centers:
        tpl_true -= 0.45 * np.exp(-0.5 * ((x - c) / 0.0008) ** 2).astype(np.float32)
    tpl_true_2d = tpl_true[None, :]  # [1, L]

    # Inject a large K = 4,000 m/s (~5.5 px) Keplerian signal across 16 epochs
    n_ep = 16
    phases = np.linspace(0.0, 2.0 * np.pi, n_ep, endpoint=False)
    v_true = 4000.0 * np.sin(phases)
    flux = fourier_doppler_shift_1d(
        torch.from_numpy(tpl_true_2d).unsqueeze(0).expand(n_ep, -1, -1),
        torch.from_numpy(v_true),
        grid,
    ).numpy()
    sig = np.full_like(flux, 1e-3)
    dq = np.ones_like(flux)

    # Inject 3 corrupted/flare/low-SNR epochs
    dq[0, :, :600] = 0.0
    flux[1] += 0.35
    snr = np.full(n_ep, 120.0)
    snr[2] = 5.0

    clean_mask = select_clean_template_epochs(flux, dq, order_snr=snr)
    assert not clean_mask[0]
    assert not clean_mask[1]
    assert not clean_mask[2]
    assert int(np.sum(clean_mask)) == n_ep - 3

    tpl_1pass = compute_template(flux[clean_mask], dq[clean_mask]).numpy()
    tpl_2pass = compute_two_pass_template(flux, sig, dq, grid, epoch_mask=clean_mask, max_shift_m_s=10000.0).numpy()
    # 1-pass median smears out the line cores; 2-pass preserves the true 0.45 line depth
    depth_1pass = float(np.max(1.0 - tpl_1pass[:, 256:-256]))
    depth_2pass = float(np.max(1.0 - tpl_2pass[:, 256:-256]))
    assert depth_1pass < 0.30
    assert abs(depth_2pass - 0.45) < 0.03


def test_gls_bootstrap_fap_and_window_function() -> None:
    rng = np.random.default_rng(123)
    t = np.sort(rng.uniform(0.0, 120.0, size=45))
    y = 4.5 * np.sin(2.0 * np.pi * t / 17.3) + rng.normal(0.0, 0.4, size=t.size)
    gls = compute_gls_periodogram(t, y, min_period_days=2.0, max_period_days=80.0, n_freqs=1000, n_bootstrap=100)
    assert abs(gls["best_period_days"] - 17.3) < 0.3
    assert gls["fap"] < 1e-5
    assert "bootstrap_fap" in gls
    assert gls["bootstrap_fap"] <= 1.0 / 101.0 + 1e-9

    win = compute_window_function(t, min_period_days=2.0, max_period_days=80.0, n_freqs=1000)
    assert win["window_power"].shape == gls["power"].shape
    assert 0.0 <= float(np.min(win["window_power"]))
    assert float(np.max(win["window_power"])) <= 1.0 + 1e-9


def test_gaia_dr4_client_and_astrometric_vetting() -> None:
    from unittest.mock import MagicMock, patch
    from prism_rv.data.gaia_dr4 import query_gaia_dr4_source, vet_gaia_dr4_astrometry

    cone_resp = MagicMock()
    cone_resp.status_code = 200
    cone_resp.json.return_value = {
        "data": [
            [1234567890123456789, 215.5731, -28.0812, 27.61, 0.02, 7.21, 0.903, "SINGLE_STAR", 5780.0, False],
            [9876543210987654321, 215.5800, -28.0900, 1.20, 0.15, 14.50, 1.05, "SINGLE_STAR", 4800.0, False],
        ]
    }
    nss_resp = MagicMock()
    nss_resp.status_code = 200
    nss_resp.json.return_value = {"data": [[0]]}

    with patch("prism_rv.data.gaia_dr4.requests.get", side_effect=[cone_resp, nss_resp]):
        src = query_gaia_dr4_source(215.5730, -28.0810)

    assert src is not None
    assert src.source_id == 1234567890123456789
    assert src.non_single_star == 0
    assert src.distance_pc is not None and abs(src.distance_pc - 1000.0 / 27.61) < 1e-6

    vet_ok = vet_gaia_dr4_astrometry(src, max_ruwe=1.4)
    assert vet_ok["available"] is True
    assert vet_ok["is_single_star_ok"] is True
    assert vet_ok["flags"] == []

    # High-RUWE + NSS + SB2 binary should be flagged
    bad_src = type(src)(**{**src.to_dict(), "ruwe": 2.15, "non_single_star": 1, "rv_assumed_sb2": True})
    vet_bad = vet_gaia_dr4_astrometry(bad_src, max_ruwe=1.4)
    assert vet_bad["is_single_star_ok"] is False
    assert vet_bad["ruwe_ok"] is False
    assert vet_bad["nss_ok"] is False
    assert len(vet_bad["flags"]) == 3

    # Missing Gaia data should not crash or reject
    vet_none = vet_gaia_dr4_astrometry(None)
    assert vet_none["available"] is False
    assert vet_none["is_single_star_ok"] is True


def test_ohp_specs_lsf_convolution_and_adaptive_depth_bins() -> None:
    from prism_rv import ELODIE, SOPHIE_HE, SOPHIE_HR
    from prism_rv.contracts import INSTRUMENT_REGISTRY
    from prism_rv.data.ohp_spectrographs import convolve_to_instrument_lsf

    assert SOPHIE_HR.name in INSTRUMENT_REGISTRY and SOPHIE_HR.resolving_power == 75_000.0
    assert SOPHIE_HE.name in INSTRUMENT_REGISTRY and SOPHIE_HE.resolving_power == 40_000.0
    assert ELODIE.name in INSTRUMENT_REGISTRY and ELODIE.resolving_power == 42_000.0

    grid = LogLambdaGridSpec.from_instrument(HARPS, num_pixels=1024)
    tpl = _synthetic_template(n_orders=2, length=1024).numpy()
    sig = np.full_like(tpl, 0.005)

    # Broadening HARPS (115k) -> ELODIE (42k) should dilute peak depth while conserving mean absorption
    tpl_el, sig_el = convolve_to_instrument_lsf(tpl, sig, grid, source_r=HARPS.resolving_power, target_r=ELODIE.resolving_power)
    assert float(np.max(1.0 - tpl_el)) < float(np.max(1.0 - tpl))
    assert abs(float(np.mean(1.0 - tpl_el)) - float(np.mean(1.0 - tpl))) < 1e-4
    assert float(np.mean(sig_el)) < float(np.mean(sig))

    # Adaptive depth bins should extract finite features cleanly on broadened ELODIE-resolution spectra
    ext = PhysicsInvariantRVModel(grid, torch.from_numpy(tpl_el), num_orders=2, hidden_dim=0, adaptive_depth_bins=True).eval()
    f_batch = torch.from_numpy(tpl_el[None, :, :]).repeat(4, 1, 1)
    s_batch = torch.from_numpy(sig_el[None, :, :]).repeat(4, 1, 1)
    dq_batch = torch.ones_like(f_batch)
    ec_batch = torch.tensor([[0.0, ELODIE.default_lsf_fwhm_km_s, 1.2, 120.0]] * 4, dtype=torch.float32)
    v0, feats = ext.extract_physics_features(f_batch, s_batch, dq_batch, ec_batch)
    assert torch.isfinite(v0).all() and torch.isfinite(feats).all()


def test_prism_rv_visnir_model_doppler_invariance_and_carmenes_url() -> None:
    from prism_rv import CARMENES_NIR, CARMENES_VIS, PRISMRVVisNIRModel
    from prism_rv.data.carmenes import accref_to_static_fits_url

    assert CARMENES_VIS.resolving_power == 94_600.0 and CARMENES_NIR.resolving_power == 80_400.0
    static_url = accref_to_static_fits_url(
        "http://dc.g-vo.org/getproduct/carmenes/data/J20450%2B444/car-20160423T04h04m54s-sci-gtoc-vis_A.fits"
    )
    assert static_url == "https://dc.g-vo.org/carmenes/q/sdl/static/J20450+444/car-20160423T04h04m54s-sci-gtoc-vis_A.fits"

    grid = LogLambdaGridSpec.from_instrument(CARMENES_VIS, num_pixels=1024)
    tpl = _synthetic_template(n_orders=4, length=1024)
    model = PRISMRVVisNIRModel(n_features=8, n_experts=3).eval()
    assert sum(p.numel() for p in model.parameters()) == 27
    with torch.no_grad():
        model.expert_weights.copy_(torch.randn_like(model.expert_weights) * 0.5)

    ext = PhysicsInvariantRVModel(grid, tpl, num_orders=4, hidden_dim=0).eval()
    clean_4 = (0, 1, 2, 3, 40 - 11, 41 - 11)
    v_true = np.array([-8.0, 0.0, 5.5, 11.0, -3.2, 4.1], dtype=np.float64)
    flux = fourier_doppler_shift_1d(tpl.unsqueeze(0).expand(v_true.size, -1, -1), torch.from_numpy(v_true), grid).numpy()
    sig = np.full_like(flux, 0.005)
    dq = np.ones_like(flux)
    ec = np.array([[5.0, CARMENES_VIS.default_lsf_fwhm_km_s, 1.2, 85.0]] * v_true.size, dtype=np.float32)
    ha = np.array([0.82, 0.85, 0.81, 0.88, 0.83, 0.84], dtype=np.float64)
    irt = np.array([0.55, 0.56, 0.54, 0.58, 0.55, 0.56], dtype=np.float64)

    # Exact Doppler-gauge invariance: adding +17.5 m/s must shift prediction by exactly +17.5 m/s
    rv_base = model.predict_star(
        ext, torch.ones(1, 8), flux, sig, dq, ec, tpl.unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_4, halpha_index=ha, caii_irt_index=irt,
    )
    flux_shifted = fourier_doppler_shift_1d(
        tpl.unsqueeze(0).expand(v_true.size, -1, -1), torch.from_numpy(v_true + 17.5), grid
    ).numpy()
    rv_shifted = model.predict_star(
        ext, torch.ones(1, 8), flux_shifted, sig, dq, ec, tpl.unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_4, halpha_index=ha, caii_irt_index=irt,
    )
    assert float(np.max(np.abs((rv_shifted - rv_base) - 17.5))) < 1e-2

    # NIR-only graceful fallback (no H-alpha or Ca II IRT)
    rv_nir = model.predict_star(
        ext, torch.ones(1, 8), flux, sig, dq, ec, tpl.unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_4, halpha_index=None, caii_irt_index=None,
    )
    assert np.isfinite(rv_nir).all()
