"""Unit tests for PRISM-RV (v9.5 +Ca II H&K and v9-moe fallback)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from prism_rv import (
    BoundedMoELinearRV,
    HARPS,
    HARPS_N_SOLAR,
    LogLambdaGridSpec,
    PRISMRVModel,
    PhysicsInvariantRVModel,
    TemplateMatchingBaseline,
    V9_MOE_CLEAN_IDX,
    chromatic_consistency,
    compute_relative_cahk,
    fit_stage2_models,
    fourier_doppler_shift_1d,
    nightly_bin_rv,
    split_half_phase_coherence,
)
from prism_rv.metrics import compute_gls_periodogram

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
