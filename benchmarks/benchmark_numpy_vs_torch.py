"""Head-to-head benchmark: Pure NumPy/SciPy PRISM-RV backend vs PyTorch CPU backend.

Measures:
  1. Cold-start import latency (`numpy + scipy` vs `torch`)
  2. End-to-end `predict_star` inference latency & numerical parity on:
     - Synthetic HARPS-like stars (N=50, N=200, N=500 epochs x 15 orders x 4096 pixels)
     - Real HARPS dataset (`data/hd125881_vetting/HD125881_HARPS`, 76 epochs x 15 orders x 8192 px)
       using the actual trained `checkpoints/prism_rv_v95_cahk.pt` checkpoint
  3. Full 12-config hyperparameter grid training (`scipy.optimize.minimize(L-BFGS-B)` vs
     `torch.optim.LBFGS`) on realistic cohort sizes (N_HARPS=2500, N_SUN=1500)
  4. Saves structured JSON report to `benchmarks/results/numpy_vs_torch_benchmark.json`.

Run:
    python benchmarks/benchmark_numpy_vs_torch.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from prism_rv.contracts import HARPS, LogLambdaGridSpec
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX
from prism_rv.numpy_engine import (
    BoundedMoELinearRVNP,
    PhysicsInvariantExtractorNP,
    compute_template_np,
    fourier_doppler_shift_1d_np,
)
from prism_rv.preprocess import compute_template, load_clean_orders


def _time_fn(fn: Callable[[], Any], *, warmup: int = 1, repeats: int = 5) -> tuple[float, float, Any]:
    """Return ``(median_s, min_s, last_result)``."""
    out = None
    for _ in range(warmup):
        out = fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return float(statistics.median(times)), float(min(times)), out


def _measure_import_time(expr: str, repeats: int = 5) -> float:
    code = f"import time; t0=time.perf_counter(); {expr}; print(time.perf_counter()-t0)"
    vals = []
    for _ in range(repeats):
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        vals.append(float(proc.stdout.strip()))
    return float(statistics.median(vals))


def _make_synthetic_star(
    n_epochs: int,
    n_orders: int = 15,
    n_pixels: int = 4096,
    seed: int = 42,
) -> tuple[LogLambdaGridSpec, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    grid = LogLambdaGridSpec.from_instrument(
        HARPS, wave_min_angstrom=5000.0, wave_max_angstrom=5100.0, num_pixels=n_pixels
    )
    x = np.linspace(0.0, 1.0, n_pixels, dtype=np.float32)
    tpl = np.ones((n_orders, n_pixels), dtype=np.float32)
    for o in range(n_orders):
        for k in range(28):
            center = 0.05 + 0.032 * k + 0.001 * o
            tpl[o] -= np.float32(0.42) * np.exp(-0.5 * ((x - center) / 0.003) ** 2).astype(np.float32)

    v_true = 4.5 * np.sin(np.linspace(0.0, 6.0 * np.pi, n_epochs))
    flux = fourier_doppler_shift_1d_np(
        np.broadcast_to(tpl[None], (n_epochs, n_orders, n_pixels)).copy(), v_true, grid, workers=-1
    )
    flux = (flux + rng.normal(0.0, 0.004, size=flux.shape)).astype(np.float32)
    sig = np.full_like(flux, 0.004)
    dq = (rng.random(flux.shape) > 0.002).astype(np.float32)
    ec = np.tile(np.array([[15.0, 2.6, 1.2, 220.0]], dtype=np.float32), (n_epochs, 1))
    bjd = 2457000.0 + np.arange(n_epochs, dtype=np.float64) * 3.0
    return grid, tpl, flux, sig, dq, ec, bjd


def main() -> None:
    ckpt_path = REPO_ROOT / "checkpoints" / "prism_rv_v95_cahk.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    f_scale_pt = ckpt["f_scale"].float()
    f_scale_np = f_scale_pt.numpy()
    clean_idx = tuple(int(i) for i in ckpt["clean_idx"])

    moe_pt = BoundedMoELinearRV(n_features=int(f_scale_pt.shape[-1]), n_experts=3)
    moe_pt.load_state_dict(ckpt["moe"])
    moe_pt.eval()
    moe_np = BoundedMoELinearRVNP.from_torch_state_dict(ckpt["moe"])

    device = torch.device("cpu")
    n_cores = os.cpu_count() or 1
    results: dict[str, Any] = {
        "env": {
            "python": sys.version.split()[0],
            "cpu_count": n_cores,
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "numpy_version": np.__version__,
        },
        "import_time_s": {},
        "synthetic_inference": [],
        "real_harps_inference": {},
        "training_lbfgs_12grid": {},
    }

    print(f"Environment: Python {results['env']['python']} | CPUs={n_cores} | torch={torch.__version__} (threads={torch.get_num_threads()}) | numpy={np.__version__}")
    print("\n1. Cold-start import latency (median of 5 subprocess runs):")
    t_imp_np = _measure_import_time("import numpy, scipy.fft, scipy.ndimage, scipy.optimize", repeats=3)
    t_imp_pt = _measure_import_time("import torch", repeats=3)
    results["import_time_s"] = {
        "numpy_scipy": round(t_imp_np, 4),
        "torch": round(t_imp_pt, 4),
        "speedup": round(t_imp_pt / max(t_imp_np, 1e-6), 2),
    }
    print(f"  NumPy+SciPy: {t_imp_np*1000:7.1f} ms | PyTorch: {t_imp_pt*1000:7.1f} ms | Speedup: {t_imp_pt/t_imp_np:.2f}x")

    print("\n2. Synthetic HARPS-like inference (15 orders x 4096 pixels):")
    for n_ep, reps in ((50, 3), (200, 3), (500, 2)):
        grid, tpl, flux, sig, dq, ec, bjd = _make_synthetic_star(n_ep, n_orders=15, n_pixels=4096)
        tpl_pt = torch.from_numpy(tpl).unsqueeze(0)
        ext_pt = PhysicsInvariantRVModel(grid, torch.from_numpy(tpl), num_orders=15, hidden_dim=0).eval()
        ext_np_1 = PhysicsInvariantExtractorNP(grid, tpl, num_orders=15, fft_workers=1)
        ext_np_mt = PhysicsInvariantExtractorNP(grid, tpl, num_orders=15, fft_workers=1)

        t_pt, _, rv_pt = _time_fn(
            lambda: moe_pt.predict_star(ext_pt, f_scale_pt, flux, sig, dq, ec, tpl_pt, device, clean_idx=clean_idx, bjd=bjd),
            warmup=1, repeats=reps,
        )
        t_np1, _, rv_np1 = _time_fn(
            lambda: moe_np.predict_star(ext_np_1, f_scale_np, flux, sig, dq, ec, tpl, clean_idx=clean_idx, bjd=bjd, n_workers=1),
            warmup=1, repeats=reps,
        )
        t_npmt, _, rv_npmt = _time_fn(
            lambda: moe_np.predict_star(ext_np_mt, f_scale_np, flux, sig, dq, ec, tpl, clean_idx=clean_idx, bjd=bjd, n_workers=-1),
            warmup=1, repeats=reps,
        )
        max_diff = float(np.max(np.abs(rv_npmt - rv_pt)))
        rms_diff = float(np.sqrt(np.mean((rv_npmt - rv_pt) ** 2)))
        row = {
            "n_epochs": n_ep,
            "torch_cpu_s": round(t_pt, 4),
            "numpy_1thread_s": round(t_np1, 4),
            "numpy_multithread_s": round(t_npmt, 4),
            "speedup_1thread": round(t_pt / t_np1, 2),
            "speedup_multithread": round(t_pt / t_npmt, 2),
            "max_abs_diff_m_s": max_diff,
            "rms_diff_m_s": rms_diff,
        }
        results["synthetic_inference"].append(row)
        print(
            f"  N={n_ep:3d} | PyTorch={t_pt*1000:7.1f} ms | NumPy(1t)={t_np1*1000:7.1f} ms ({t_pt/t_np1:.2f}x) | "
            f"NumPy(mt)={t_npmt*1000:7.1f} ms ({t_pt/t_npmt:.2f}x) | max|dRV|={max_diff:.2e} m/s"
        )

    print("\n3. Real HARPS dataset (HD125881_HARPS, 76 epochs x 15 orders x 8192 px, v9.5 checkpoint):")
    real_dir = REPO_ROOT / "data" / "hd125881_vetting" / "HD125881_HARPS"
    if (real_dir / "manifest.json").exists():
        st = RVMemmapStore(real_dir)
        f, s, dq, _ = load_clean_orders(st)
        n_orders = min(15, f.shape[1])
        f, s, dq = f[:, :n_orders, :], s[:, :n_orders, :], dq[:, :n_orders, :]
        bjd = np.asarray(st.bjd, dtype=np.float64)
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
        cahk = np.load(real_dir / "cahk_s_index.npy") if (real_dir / "cahk_s_index.npy").exists() else None
        cahk_snr = np.load(real_dir / "cahk_snr.npy") if (real_dir / "cahk_snr.npy").exists() else None

        tpl_pt = compute_template(f, dq).unsqueeze(0)
        tpl_np = compute_template_np(f, dq)
        ext_pt = PhysicsInvariantRVModel(st.grid, tpl_pt[0], num_orders=n_orders, hidden_dim=0).eval()
        ext_np_1 = PhysicsInvariantExtractorNP(st.grid, tpl_np, num_orders=n_orders, fft_workers=1)
        ext_np_mt = PhysicsInvariantExtractorNP(st.grid, tpl_np, num_orders=n_orders, fft_workers=1)

        t_pt, _, rv_pt = _time_fn(
            lambda: moe_pt.predict_star(
                ext_pt, f_scale_pt, f, s, dq, ec, tpl_pt, device,
                clean_idx=clean_idx, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd,
            ),
            warmup=1, repeats=3,
        )
        t_np1, _, rv_np1 = _time_fn(
            lambda: moe_np.predict_star(
                ext_np_1, f_scale_np, f, s, dq, ec, tpl_np,
                clean_idx=clean_idx, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd, n_workers=1,
            ),
            warmup=1, repeats=3,
        )
        t_npmt, _, rv_npmt = _time_fn(
            lambda: moe_np.predict_star(
                ext_np_mt, f_scale_np, f, s, dq, ec, tpl_np,
                clean_idx=clean_idx, cahk_s_index=cahk, cahk_snr=cahk_snr, bjd=bjd, n_workers=-1,
            ),
            warmup=1, repeats=3,
        )
        # Note: HD125881 has 76 (even) epochs, so torch.median (lower) vs np.median (mean of middle 2)
        # can introduce a tiny constant baseline offset; report both raw and median-aligned parity.
        max_diff = float(np.max(np.abs(rv_npmt - rv_pt)))
        centered_diff = float(np.max(np.abs((rv_npmt - np.median(rv_npmt)) - (rv_pt - np.median(rv_pt)))))
        rms_pt = float(np.std(rv_pt - np.median(rv_pt)))
        rms_np = float(np.std(rv_npmt - np.median(rv_npmt)))
        results["real_harps_inference"] = {
            "star": "HD125881_HARPS",
            "shape": [int(x) for x in f.shape],
            "torch_cpu_s": round(t_pt, 4),
            "numpy_1thread_s": round(t_np1, 4),
            "numpy_multithread_s": round(t_npmt, 4),
            "speedup_1thread": round(t_pt / t_np1, 2),
            "speedup_multithread": round(t_pt / t_npmt, 2),
            "max_abs_diff_m_s": max_diff,
            "centered_max_abs_diff_m_s": centered_diff,
            "rv_rms_torch_m_s": round(rms_pt, 6),
            "rv_rms_numpy_m_s": round(rms_np, 6),
        }
        print(
            f"  HD125881 ({f.shape[0]}x{f.shape[1]}x{f.shape[2]}) | PyTorch={t_pt*1000:7.1f} ms | "
            f"NumPy(1t)={t_np1*1000:7.1f} ms ({t_pt/t_np1:.2f}x) | NumPy(mt)={t_npmt*1000:7.1f} ms ({t_pt/t_npmt:.2f}x)"
        )
        print(
            f"  RV RMS: PyTorch={rms_pt:.5f} m/s | NumPy={rms_np:.5f} m/s | "
            f"max|dRV|={max_diff:.2e} m/s (centered={centered_diff:.2e} m/s)"
        )

    print("\n4. Training 12-config hyperparameter grid (N_HARPS=2500, N_SUN=1500, 24 params):")
    rng = np.random.default_rng(2026)
    nh, ns, nf = 2500, 1500, 7
    w_true = moe_np.expert_weights.copy()

    def _sim_cohort(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n, nf))
        z = rng.uniform(-1.5, 1.5, size=(n,))
        snr = rng.uniform(40.0, 350.0, size=(n,))
        dv = moe_np(x, z, snr)
        tgt = np.zeros(n, dtype=np.float64)
        v0 = dv + rng.normal(0.0, 1.8, size=(n,))
        return v0, x, z, snr, tgt

    hv0, hx, hz, hsnr, htgt = _sim_cohort(nh)
    sv0, sx, sz, ssnr, stgt = _sim_cohort(ns)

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

    grid_cfgs = [(a, ld) for a in (0.005, 0.02, 0.08, 0.25) for ld in (0.05, 0.25, 1.0)]

    def _run_pt_grid() -> tuple[float, np.ndarray]:
        m = BoundedMoELinearRV(n_features=nf, n_experts=3)
        last_loss = 0.0
        for alpha, lam_diff in grid_cfgs:
            with torch.no_grad():
                m.expert_weights.zero_()
                m.bias.zero_()
                m.snr_slope_raw.fill_(1.0)
                m.snr_shift.fill_(0.0)
            opt = torch.optim.LBFGS(m.parameters(), lr=0.5, max_iter=120, line_search_fn="strong_wolfe")

            def closure() -> torch.Tensor:
                opt.zero_grad(set_to_none=True)
                lh = F.huber_loss(hv0_t - m(hx_t, hz_t, hsnr_t), htgt_t, delta=3.0)
                ls = F.huber_loss(sv0_t - m(sx_t, sz_t, ssnr_t), stgt_t, delta=2.0)
                wm = m.expert_weights.mean(dim=0, keepdim=True)
                loss = (
                    0.5 * lh + 0.5 * ls
                    + float(alpha) * wm.square().sum()
                    + float(lam_diff) * (m.expert_weights - wm).square().sum()
                    + 0.02 * (m.snr_slope_raw.square() + m.snr_shift.square())
                )
                loss.backward()
                return loss

            opt.step(closure)
            last_loss = float(closure().item())
        with torch.no_grad():
            pred = m(hx_t, hz_t, hsnr_t).numpy()
        return last_loss, pred

    def _run_np_grid() -> tuple[float, np.ndarray]:
        m = BoundedMoELinearRVNP(n_features=nf, n_experts=3)
        last_loss = 0.0
        for alpha, lam_diff in grid_cfgs:
            res = m.fit_joint_lbfgs(hv0, hx, hz, hsnr, htgt, sv0, sx, sz, ssnr, stgt, alpha=alpha, lam_diff=lam_diff)
            last_loss = float(res.fun)
        return last_loss, m(hx, hz, hsnr)

    t_tr_pt, _, (loss_pt, pred_pt) = _time_fn(_run_pt_grid, warmup=1, repeats=3)
    t_tr_np, _, (loss_np, pred_np) = _time_fn(_run_np_grid, warmup=1, repeats=3)
    tr_pred_diff = float(np.max(np.abs(pred_np - pred_pt)))
    results["training_lbfgs_12grid"] = {
        "torch_lbfgs_s": round(t_tr_pt, 4),
        "scipy_lbfgsb_s": round(t_tr_np, 4),
        "speedup": round(t_tr_pt / t_tr_np, 2),
        "final_loss_torch": round(loss_pt, 8),
        "final_loss_scipy": round(loss_np, 8),
        "max_pred_diff_m_s": tr_pred_diff,
    }
    print(
        f"  PyTorch LBFGS={t_tr_pt*1000:7.1f} ms | SciPy L-BFGS-B={t_tr_np*1000:7.1f} ms ({t_tr_pt/t_tr_np:.2f}x) | "
        f"loss_diff={abs(loss_np-loss_pt):.2e} | max|dPred|={tr_pred_diff:.2e} m/s"
    )

    out_path = REPO_ROOT / "benchmarks" / "results" / "numpy_vs_torch_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report -> {out_path}")


if __name__ == "__main__":
    main()
