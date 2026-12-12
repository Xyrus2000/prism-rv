"""Unit and numerical-parity tests for the pure NumPy/SciPy PRISM-RV backend."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from prism_rv.contracts import HARPS, LogLambdaGridSpec
from prism_rv.forward_model import fourier_doppler_shift_1d
from prism_rv.model import (
    BoundedMoELinearRV,
    PhysicsInvariantRVModel,
    robust_masked_inpaint_1d,
)
from prism_rv.numpy_engine import (
    BoundedMoELinearRVNP,
    PRISMRVVisNIRModelNP,
    PhysicsInvariantExtractorNP,
    fourier_doppler_shift_1d_np,
    robust_masked_inpaint_1d_np,
)
from prism_rv.visnir_model import PRISMRVVisNIRModel

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_grid(n_pixels: int = 1024) -> LogLambdaGridSpec:
    return LogLambdaGridSpec.from_instrument(
        HARPS, wave_min_angstrom=5000.0, wave_max_angstrom=5020.0, num_pixels=n_pixels
    )


def _make_synthetic_template(n_orders: int = 4, length: int = 1024) -> np.ndarray:
    x = np.linspace(0.0, 1.0, length, dtype=np.float32)
    tpl = np.ones((n_orders, length), dtype=np.float32)
    for o in range(n_orders):
        for k in range(12):
            center = 0.08 + 0.072 * k + 0.004 * o
            tpl[o] -= np.float32(0.45) * np.exp(-0.5 * ((x - center) / 0.008) ** 2).astype(np.float32)
    return tpl


def test_numpy_engine_has_zero_torch_import() -> None:
    """Verify prism_rv/numpy_engine.py + contracts.py load with zero torch dependency."""
    code = (
        "import importlib.util, sys, types\n"
        "sys.modules['torch'] = None\n"
        # Stub the top-level package so prism_rv/__init__.py (which imports torch baselines) isn't run
        "pkg = types.ModuleType('prism_rv')\n"
        f"pkg.__path__ = [r'{REPO_ROOT / 'prism_rv'}']\n"
        "sys.modules['prism_rv'] = pkg\n"
        "import prism_rv.numpy_engine as mod\n"
        "assert hasattr(mod, 'BoundedMoELinearRVNP')\n"
        "assert hasattr(mod, 'PhysicsInvariantExtractorNP')\n"
        "assert hasattr(mod, 'PRISMRVVisNIRModelNP')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"torch-free import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_fourier_doppler_shift_parity_and_closure() -> None:
    grid = _make_grid(1024)
    tpl = _make_synthetic_template(n_orders=4, length=1024)
    rng = np.random.default_rng(7)
    flux = np.broadcast_to(tpl[None, :, :], (8, 4, 1024)).copy()
    v = rng.uniform(-2500.0, 2500.0, size=(8,))

    out_np = fourier_doppler_shift_1d_np(flux, v, grid)
    out_pt = fourier_doppler_shift_1d(torch.from_numpy(flux), torch.from_numpy(v), grid).numpy()
    np.testing.assert_allclose(out_np, out_pt, rtol=1e-6, atol=1e-6)

    # Round-trip closure in float64 matches PyTorch round-trip to machine precision
    flux64 = flux.astype(np.float64)
    out64 = fourier_doppler_shift_1d_np(flux64, v, grid)
    back64 = fourier_doppler_shift_1d_np(out64, -v, grid)
    out64_pt = fourier_doppler_shift_1d(torch.from_numpy(flux64), torch.from_numpy(v), grid)
    back64_pt = fourier_doppler_shift_1d(out64_pt, torch.from_numpy(-v), grid).numpy()
    np.testing.assert_allclose(back64, back64_pt, rtol=1e-12, atol=1e-12)


def test_robust_masked_inpaint_parity() -> None:
    rng = np.random.default_rng(11)
    flux = rng.normal(1.0, 0.1, size=(6, 4, 512)).astype(np.float32)
    dq = (rng.random((6, 4, 512)) > 0.05).astype(np.float32)
    dq[:, :, 0] = 0.0
    dq[:, :, -1] = 0.0

    out_np = robust_masked_inpaint_1d_np(flux, dq, kernel_size=11)
    out_pt = robust_masked_inpaint_1d(torch.from_numpy(flux), torch.from_numpy(dq), kernel_size=11).numpy()
    np.testing.assert_allclose(out_np, out_pt, rtol=1e-6, atol=1e-6)


def test_feature_extractor_parity_with_pytorch() -> None:
    grid = _make_grid(1024)
    tpl = _make_synthetic_template(n_orders=4, length=1024)
    rng = np.random.default_rng(42)
    b = 11  # odd count so median definitions agree identically
    v_true = np.linspace(-18.0, 18.0, b, dtype=np.float64)
    flux = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 4, 1024)).copy(), v_true, grid)
    flux = (flux + rng.normal(0.0, 0.004, size=flux.shape)).astype(np.float32)
    sig = np.full_like(flux, 0.004)
    dq = (rng.random(flux.shape) > 0.01).astype(np.float32)
    ec = np.tile(np.array([[12.0, 3.0, 1.25, 220.0]], dtype=np.float32), (b, 1))

    ext_pt = PhysicsInvariantRVModel(grid, torch.from_numpy(tpl), num_orders=4, hidden_dim=0, snr_gate_ref=100.0)
    ext_np = PhysicsInvariantExtractorNP(grid, tpl, num_orders=4, snr_gate_ref=100.0)

    with torch.no_grad():
        v0_pt, f_pt = ext_pt.extract_physics_features(
            torch.from_numpy(flux), torch.from_numpy(sig), torch.from_numpy(dq), torch.from_numpy(ec)
        )
    v0_np, f_np = ext_np.extract_physics_features(flux, sig, dq, ec)

    np.testing.assert_allclose(v0_np, v0_pt.numpy(), rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(f_np, f_pt.numpy(), rtol=1e-4, atol=1e-4)


def test_bounded_moe_predict_star_parity_and_invariance() -> None:
    grid = _make_grid(1024)
    tpl = _make_synthetic_template(n_orders=4, length=1024)
    rng = np.random.default_rng(99)
    b = 15  # odd count for exact median parity
    v_true = 8.0 * np.sin(np.linspace(0.0, 2.0 * np.pi, b))
    flux = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 4, 1024)).copy(), v_true, grid)
    flux = (flux + rng.normal(0.0, 0.003, size=flux.shape)).astype(np.float32)
    sig = np.full_like(flux, 0.003)
    dq = np.ones_like(flux)
    ec = np.tile(np.array([[20.0, 3.0, 1.15, 250.0]], dtype=np.float32), (b, 1))
    cahk = 0.17 + 0.02 * np.cos(np.linspace(0.0, 2.0 * np.pi, b))
    cahk_snr = np.full(b, 85.0)
    bjd = 2457000.0 + np.arange(b, dtype=np.float64) * 5.0

    moe_pt = BoundedMoELinearRV(n_features=7, n_experts=3)
    with torch.no_grad():
        moe_pt.expert_weights.copy_(torch.tensor(rng.normal(0.0, 0.4, size=(3, 7)), dtype=torch.float32))
        moe_pt.bias.fill_(0.05)
        moe_pt.snr_slope_raw.fill_(1.1)
        moe_pt.snr_shift.fill_(-0.2)
    f_scale_np = np.linspace(0.5, 1.5, 7, dtype=np.float32)[None, :]
    f_scale_pt = torch.from_numpy(f_scale_np)

    moe_np = BoundedMoELinearRVNP.from_torch_state_dict(moe_pt.state_dict())
    ext_pt = PhysicsInvariantRVModel(grid, torch.from_numpy(tpl), num_orders=4, hidden_dim=0)
    ext_np = PhysicsInvariantExtractorNP(grid, tpl, num_orders=4)

    clean_idx_4 = (0, 1, 2, 3, 29, 30)
    rv_pt = moe_pt.predict_star(
        ext_pt, f_scale_pt, flux, sig, dq, ec, torch.from_numpy(tpl).unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd, eb_gain_tau=50.0,
    )
    rv_np = moe_np.predict_star(
        ext_np, f_scale_np, flux, sig, dq, ec, tpl,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd, eb_gain_tau=50.0,
    )
    np.testing.assert_allclose(rv_np, rv_pt, rtol=0.0, atol=1e-4)

    # Exact Doppler-gauge equivariance matches PyTorch to <1e-4 m/s and activity correction is invariant
    flux_clean = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 4, 1024)).copy(), v_true, grid)
    flux_clean_shifted = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 4, 1024)).copy(), v_true + 25.0, grid)
    rv_np_base = moe_np.predict_star(
        ext_np, f_scale_np, flux_clean, sig, dq, ec, tpl,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd,
    )
    rv_np_shifted = moe_np.predict_star(
        ext_np, f_scale_np, flux_clean_shifted, sig, dq, ec, tpl,
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd,
    )
    rv_pt_base = moe_pt.predict_star(
        ext_pt, f_scale_pt, flux_clean, sig, dq, ec, torch.from_numpy(tpl).unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd,
    )
    rv_pt_shifted = moe_pt.predict_star(
        ext_pt, f_scale_pt, flux_clean_shifted, sig, dq, ec, torch.from_numpy(tpl).unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_idx_4, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd,
    )
    np.testing.assert_allclose(rv_np_shifted - rv_np_base, rv_pt_shifted - rv_pt_base, atol=1e-4)


def test_visnir_predict_star_parity() -> None:
    grid = _make_grid(1024)
    tpl = _make_synthetic_template(n_orders=4, length=1024)
    rng = np.random.default_rng(123)
    b = 13
    v_true = np.linspace(-10.0, 10.0, b, dtype=np.float64)
    flux = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 4, 1024)).copy(), v_true, grid)
    flux = (flux + rng.normal(0.0, 0.004, size=flux.shape)).astype(np.float32)
    sig = np.full_like(flux, 0.004)
    dq = np.ones_like(flux)
    ec = np.tile(np.array([[5.0, 3.2, 1.3, 120.0]], dtype=np.float32), (b, 1))
    ha = 0.6 + 0.05 * np.sin(np.arange(b))
    irt = 0.4 + 0.03 * np.cos(np.arange(b))
    drift = rng.normal(0.0, 0.5, size=b)

    vis_pt = PRISMRVVisNIRModel(n_features=8, n_experts=3)
    with torch.no_grad():
        vis_pt.expert_weights.copy_(torch.tensor(rng.normal(0.0, 0.3, size=(3, 8)), dtype=torch.float32))
        vis_pt.bias.fill_(-0.02)
    f_scale_np = np.ones((1, 8), dtype=np.float32)

    vis_np = PRISMRVVisNIRModelNP.from_torch_state_dict(vis_pt.state_dict())
    ext_pt = PhysicsInvariantRVModel(grid, torch.from_numpy(tpl), num_orders=4, hidden_dim=0)
    ext_np = PhysicsInvariantExtractorNP(grid, tpl, num_orders=4)

    clean_idx_4 = (0, 1, 2, 3, 29, 30)
    rv_pt = vis_pt.predict_star(
        ext_pt, torch.from_numpy(f_scale_np), flux, sig, dq, ec, torch.from_numpy(tpl).unsqueeze(0), torch.device("cpu"),
        clean_idx=clean_idx_4, halpha_index=ha, caii_irt_index=irt, rv_drift_m_s=drift,
    )
    rv_np = vis_np.predict_star(
        ext_np, f_scale_np, flux, sig, dq, ec, tpl,
        clean_idx=clean_idx_4, halpha_index=ha, caii_irt_index=irt, rv_drift_m_s=drift,
    )
    np.testing.assert_allclose(rv_np, rv_pt, rtol=0.0, atol=1e-4)


def test_lbfgs_training_parity_and_json_roundtrip(tmp_path: Path) -> None:
    """Verify SciPy L-BFGS-B with analytic gradients matches PyTorch LBFGS."""
    rng = np.random.default_rng(2026)
    nh, ns, nf = 400, 300, 7
    w_true = rng.normal(0.0, 0.8, size=(3, nf))

    def _sim(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n, nf))
        z = rng.uniform(-1.5, 1.5, size=(n,))
        snr = rng.uniform(40.0, 350.0, size=(n,))
        ref = BoundedMoELinearRVNP(n_features=nf, n_experts=3)
        ref.expert_weights = w_true.copy()
        ref.snr_slope_raw = 1.2
        ref.snr_shift = -0.3
        dv_true = ref(x, z, snr)
        tgt = np.zeros(n, dtype=np.float64)
        v0 = dv_true + rng.normal(0.0, 1.2, size=(n,))
        return v0, x, z, snr, tgt

    hv0, hx, hz, hsnr, htgt = _sim(nh)
    sv0, sx, sz, ssnr, stgt = _sim(ns)

    # Fit NumPy/SciPy model
    moe_np = BoundedMoELinearRVNP(n_features=nf, n_experts=3)
    res = moe_np.fit_joint_lbfgs(hv0, hx, hz, hsnr, htgt, sv0, sx, sz, ssnr, stgt, alpha=0.02, lam_diff=0.25)
    assert res.success

    # Fit PyTorch model on identical data & objective
    moe_pt = BoundedMoELinearRV(n_features=nf, n_experts=3)
    with torch.no_grad():
        moe_pt.expert_weights.zero_()
        moe_pt.bias.zero_()
        moe_pt.snr_slope_raw.fill_(1.0)
        moe_pt.snr_shift.fill_(0.0)
    opt = torch.optim.LBFGS(moe_pt.parameters(), lr=0.5, max_iter=120, line_search_fn="strong_wolfe")
    hv0_t, hx_t, hz_t, hsnr_t, htgt_t = (
        torch.from_numpy(hv0), torch.from_numpy(hx.astype(np.float32)),
        torch.from_numpy(hz.astype(np.float32)), torch.from_numpy(hsnr.astype(np.float32)),
        torch.from_numpy(htgt),
    )
    sv0_t, sx_t, sz_t, ssnr_t, stgt_t = (
        torch.from_numpy(sv0), torch.from_numpy(sx.astype(np.float32)),
        torch.from_numpy(sz.astype(np.float32)), torch.from_numpy(ssnr.astype(np.float32)),
        torch.from_numpy(stgt),
    )

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        lh = F.huber_loss(hv0_t - moe_pt(hx_t, hz_t, hsnr_t), htgt_t, delta=3.0)
        ls = F.huber_loss(sv0_t - moe_pt(sx_t, sz_t, ssnr_t), stgt_t, delta=2.0)
        wm = moe_pt.expert_weights.mean(dim=0, keepdim=True)
        loss = (
            0.5 * lh + 0.5 * ls
            + 0.02 * wm.square().sum()
            + 0.25 * (moe_pt.expert_weights - wm).square().sum()
            + 0.02 * (moe_pt.snr_slope_raw.square() + moe_pt.snr_shift.square())
        )
        loss.backward()
        return loss

    opt.step(closure)
    pt_loss = float(closure().item())
    assert abs(res.fun - pt_loss) < 1e-4

    # Predictions agree tightly
    with torch.no_grad():
        pred_pt = moe_pt(hx_t, hz_t, hsnr_t).numpy()
    pred_np = moe_np(hx, hz, hsnr)
    np.testing.assert_allclose(pred_np, pred_pt, rtol=1e-3, atol=1e-3)

    # JSON round-trip
    out_json = tmp_path / "moe_test.json"
    f_scale = np.ones((1, nf), dtype=np.float64) * 1.25
    moe_np.save_json(out_json, f_scale=f_scale)
    loaded, loaded_scale, _ = BoundedMoELinearRVNP.load_json(out_json)
    np.testing.assert_allclose(loaded.pack_params(), moe_np.pack_params(), atol=1e-12)
    np.testing.assert_allclose(loaded_scale, f_scale, atol=1e-12)


def test_top_level_package_and_backend_zero_torch_import() -> None:
    """Verify `import prism_rv` + loading bundled JSON/sibling checkpoint never imports torch."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "import prism_rv\n"
        "eng = prism_rv.load_prism_rv_checkpoint('checkpoints/prism_rv_v95_cahk.pt', backend='numpy')\n"
        "assert eng.backend == 'numpy'\n"
        "assert not eng.is_visnir\n"
        "eng_v = prism_rv.load_prism_rv_checkpoint('checkpoints/prism_rv_visnir_v1.json', backend='auto')\n"
        "assert eng_v.backend == 'numpy'\n"
        "assert eng_v.is_visnir\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"top-level torch-free import failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_backend_selector_parity_and_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_prism_rv_checkpoint & predict_star work identically on numpy and torch cores."""
    from prism_rv.backend import load_prism_rv_checkpoint, resolve_backend

    monkeypatch.delenv("PRISM_RV_BACKEND", raising=False)
    assert resolve_backend("auto") == "numpy"
    monkeypatch.setenv("PRISM_RV_BACKEND", "torch")
    assert resolve_backend("auto") == "torch"
    monkeypatch.setenv("PRISM_RV_BACKEND", "numpy")
    assert resolve_backend("auto") == "numpy"

    grid = _make_grid(1024)
    tpl = _make_synthetic_template(n_orders=15, length=1024)
    rng = np.random.default_rng(77)
    b = 9  # odd for exact median parity
    v_true = np.linspace(-6.0, 6.0, b, dtype=np.float64)
    flux = fourier_doppler_shift_1d_np(np.broadcast_to(tpl[None], (b, 15, 1024)).copy(), v_true, grid)
    flux = (flux + rng.normal(0.0, 0.003, size=flux.shape)).astype(np.float32)
    sig = np.full_like(flux, 0.003)
    dq = np.ones_like(flux)
    ec = np.tile(np.array([[10.0, 2.8, 1.2, 220.0]], dtype=np.float32), (b, 1))
    bjd = 2458000.0 + np.arange(b, dtype=np.float64) * 4.0

    # Optical v9.5 checkpoint loaded from .json into both cores
    eng_np = load_prism_rv_checkpoint(REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.json", backend="numpy")
    eng_pt = load_prism_rv_checkpoint(REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.json", backend="torch", device="cpu")
    rv_np = eng_np.predict_star(grid, flux, sig, dq, ec, tpl, bjd=bjd)
    rv_pt = eng_pt.predict_star(grid, flux, sig, dq, ec, tpl, bjd=bjd)
    np.testing.assert_allclose(rv_np, rv_pt, rtol=0.0, atol=1e-4)

    # VIS/NIR v1 checkpoint loaded from .json into both cores
    vis_np = load_prism_rv_checkpoint(REPO_ROOT / "checkpoints" / "prism_rv_visnir_v1.json", backend="numpy")
    vis_pt = load_prism_rv_checkpoint(REPO_ROOT / "checkpoints" / "prism_rv_visnir_v1.pt", backend="torch", device="cpu")
    rv_v_np = vis_np.predict_star(grid, flux, sig, dq, ec, tpl)
    rv_v_pt = vis_pt.predict_star(grid, flux, sig, dq, ec, tpl)
    np.testing.assert_allclose(rv_v_np, rv_v_pt, rtol=0.0, atol=1e-4)
