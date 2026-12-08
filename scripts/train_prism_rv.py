"""Reproducible joint training & 3-benchmark evaluation for PRISM-RV v9.5 (+Ca II H&K, 24 params).

Trains the 3-expert Bounded-Gate Mixture of Spectral-Type Linear Experts jointly on
17 quiet HARPS standards + the 10-year HARPS-N Solar Cycle dataset (2015-2021 train)
and evaluates zero-shot on:
  1. 10-Year HARPS-N Solar Cycle 25 (val 2021-2023, test 2023-2025 Max)
  2. 12 Held-Out Quiet HARPS Standards (chronological test splits, >= 30 d gap)
  3. 6 100%-Unseen Real HARPS Exoplanet Hosts

Self-contained with zero external repo dependencies. Example:
    python scripts/train_prism_rv.py --data-root F:\\prism-rv-cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astropy.io import fits
import numpy as np
import torch
from torch.nn import functional as F

from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.data.splits import make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.metrics import compute_gls_periodogram
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX, compute_relative_cahk
from prism_rv.preprocess import align_harps_fiber_offset, compute_template, load_clean_orders

NAMES_7 = ["chrom_rv_slope", "depth_mean", "fwhm_mean", "bis_mean", "v_shallow_minus_deep", "core_fill_in", "cahk_rel_S"]

QUIET_COHORT_SOURCES: tuple[tuple[str, str], ...] = (
    ("eso_harps_cohort_16o", "HD_10700_TauCeti"),
    ("eso_harps_cohort_16o", "HD_109200"),
    ("eso_harps_cohort_16o", "HD_20794"),
    ("eso_harps_blind_hunt", "HD125184"),
    ("eso_harps_blind_hunt", "HD3823"),
    ("eso_harps_blind_hunt", "HD73524"),
    ("eso_harps_blind_hunt", "HD53705"),
    ("eso_harps_blind_hunt", "HD108309"),
    ("eso_harps_blind_hunt", "HD97343"),
    ("eso_harps_blind_hunt", "HD65907"),
    ("eso_harps_blind_hunt", "HD102438"),
    ("eso_harps_blind_hunt", "HD78429"),
    ("eso_harps_blind_hunt", "HD98281"),
    ("eso_harps_blind_hunt", "HD4307"),
    ("eso_harps_blind_hunt", "HD20407"),
    ("eso_harps_blind_hunt", "HD22879"),
    ("eso_harps_blind_hunt", "HD36379"),
)

UNSEEN_PLANET_HOSTS: tuple[tuple[str, str, float], ...] = (
    ("eso_harps_cohort_16o", "HD_10180", 1.06),
    ("eso_harps_cohort_16o", "HD_69830", 0.86),
    ("eso_harps_cohort_16o", "HD_40307", 0.77),
    ("eso_harps_cohort_16o", "HD_157172", 0.95),
    ("eso_harps_blind_hunt", "HD114853", 0.92),
    ("eso_harps_blind_hunt", "HD38858", 0.89),
)


def _robust_rms(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 4:
        return float("nan")
    arr = arr - float(np.median(arr))
    mad = max(1.4826 * float(np.median(np.abs(arr))), 0.5)
    m = np.abs(arr) <= 5.0 * mad
    return float(np.std(arr[m])) if int(np.sum(m)) >= 4 else float(np.std(arr))


def _clipped_rms(bjd: np.ndarray, rv: np.ndarray) -> float:
    return _robust_rms(align_harps_fiber_offset(bjd, rv))


def _iterative_planet_search(bjd: np.ndarray, rv: np.ndarray, *, max_planets: int = 3) -> dict[str, float]:
    rv_a = align_harps_fiber_offset(bjd, rv)
    rv_a = rv_a - float(np.median(rv_a))
    mad = max(1.4826 * float(np.median(np.abs(rv_a))), 0.5)
    m = np.isfinite(rv_a) & (np.abs(rv_a) <= 5.0 * mad)
    t, y = bjd[m], rv_a[m]
    best_fap = 1.0
    resid = y.copy()
    for it in range(max_planets):
        g = compute_gls_periodogram(t, resid, min_period_days=1.5, max_period_days=500.0, n_freqs=8000)
        fap = float(g["fap"])
        if it == 0:
            best_fap = fap
        if fap > 0.05:
            break
        p = float(g["best_period_days"])
        ph = 2.0 * np.pi * (t - t[0]) / p
        X = np.column_stack([np.ones_like(ph), np.cos(ph), np.sin(ph)])
        coef, *_ = np.linalg.lstsq(X, resid, rcond=None)
        resid = resid - X @ coef
    return {"resid_rms_m_s": float(np.std(resid)), "gls_fap": best_fap}


@torch.no_grad()
def _extract_star_v0_feats(
    extractor: PhysicsInvariantRVModel,
    f: np.ndarray,
    s: np.ndarray,
    dq: np.ndarray,
    ec: np.ndarray,
    tpl: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    extractor.eval()
    extractor.stellar_template.copy_(tpl)
    v0_l, f_l = [], []
    for i in range(0, f.shape[0], 32):
        v0_b, f_b = extractor.extract_physics_features(
            torch.from_numpy(f[i : i + 32]).to(device),
            torch.from_numpy(s[i : i + 32]).to(device),
            torch.from_numpy(dq[i : i + 32]).to(device),
            torch.from_numpy(ec[i : i + 32]).to(device),
        )
        v0_l.append(v0_b)
        f_l.append(f_b)
    return torch.cat(v0_l, dim=0), torch.cat(f_l, dim=0)


def _backfill_cahk_for_star(data_root: Path, star_dir: Path, sid: str, target_bjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Load or extract rest-frame Ca II H&K S-index and blue-order SNR matched by BJD."""
    cache_npy = star_dir / "cahk_s_index.npy"
    snr_npy = star_dir / "cahk_snr.npy"
    if cache_npy.exists() and snr_npy.exists():
        arr = np.load(cache_npy)
        arr_sn = np.load(snr_npy)
        if arr.shape == target_bjd.shape and arr_sn.shape == target_bjd.shape:
            return arr, arr_sn

    fits_dir = data_root / "eso_harps_fits_cache" / sid
    if not fits_dir.exists():
        fits_dir = data_root / "eso_harps_cache" / sid
    fits_files = sorted(fits_dir.glob("*.fits")) if fits_dir.exists() else []
    rb, rs, rsn = [], [], []
    for fp in fits_files:
        try:
            with fits.open(fp) as hdul:
                h0 = hdul[0].header
                h1 = hdul[1].header if len(hdul) > 1 else h0
                tbl = hdul[1].data
                names = {n.upper(): n for n in (tbl.names or [])}
                w = np.asarray(tbl[names.get("WAVE") or names.get("WAVELENGTH")], dtype=np.float64).reshape(-1)
                fl = np.asarray(tbl[names["FLUX"]], dtype=np.float64).reshape(-1)
                e_col = names.get("ERR") or names.get("FLUX_ERR") or names.get("ERROR")
                er = np.asarray(tbl[e_col], dtype=np.float64).reshape(-1) if e_col is not None else None
                if float(np.nanmedian(w)) < 1500.0:
                    w = w * 10.0
                bjd_v = float(h0.get("HIERARCH ESO DRS BJD", h0.get("MJD-OBS", h1.get("HIERARCH ESO DRS BJD", np.nan))))
                if np.isfinite(bjd_v) and bjd_v < 2_400_000.0:
                    bjd_v += 2_400_000.5
                vsys = float(h0.get("HIERARCH ESO DRS CCF RVC", h0.get("HIERARCH ESO DRS CCF RV", 0.0)))
                if not np.isfinite(vsys):
                    vsys = 0.0
                w_rest = w / (1.0 + vsys / 299_792.458)

                def _b(c: float, hw: float) -> float:
                    m = (np.abs(w_rest - c) <= hw) & np.isfinite(fl)
                    return float(np.nanmedian(fl[m])) if int(np.sum(m)) >= 3 else float("nan")

                fk, fh, fv, fr = _b(3933.66, 0.55), _b(3968.47, 0.55), _b(3901.07, 10.0), _b(4001.07, 10.0)
                s_val = (fk + fh) / max(fv + fr, 1e-12) if np.all(np.isfinite([fk, fh, fv, fr])) and (fv + fr) > 0 else float("nan")

                sn_val = float("nan")
                m_vr = ((np.abs(w_rest - 3901.07) <= 10.0) | (np.abs(w_rest - 4001.07) <= 10.0)) & np.isfinite(fl) & (fl > 0.0)
                if er is not None:
                    m_e = m_vr & np.isfinite(er) & (er > 0.0)
                    if int(np.sum(m_e)) >= 10:
                        sn_val = float(np.nanmedian(fl[m_e] / er[m_e]))
                if not np.isfinite(sn_val):
                    hdr_sn = [float(h0[k]) for k in ("HIERARCH ESO DRS SPE EXT SN4", "HIERARCH ESO DRS SPE EXT SN5", "HIERARCH ESO DRS SPE EXT SN6") if k in h0 and np.isfinite(float(h0[k])) and float(h0[k]) > 0]
                    if hdr_sn:
                        sn_val = float(np.median(hdr_sn))
                    elif int(np.sum(m_vr)) >= 10:
                        sn_val = float(np.sqrt(np.nanmedian(fl[m_vr])))

                rb.append(bjd_v)
                rs.append(s_val)
                rsn.append(sn_val)
        except Exception:
            continue

    rb_a, rs_a, rsn_a = np.asarray(rb, dtype=np.float64), np.asarray(rs, dtype=np.float64), np.asarray(rsn, dtype=np.float64)
    out = np.full(target_bjd.shape, np.nan, dtype=np.float64)
    out_sn = np.full(target_bjd.shape, np.nan, dtype=np.float64)
    if rb_a.size > 0:
        for i, bt in enumerate(target_bjd):
            j = int(np.argmin(np.abs(rb_a - bt)))
            if abs(rb_a[j] - bt) < 0.05:
                out[i] = rs_a[j]
                out_sn[i] = rsn_a[j]
    np.save(cache_npy, out)
    np.save(snr_npy, out_sn)
    return out, out_sn


def _extract_7d(
    extractor: PhysicsInvariantRVModel,
    f: np.ndarray,
    s: np.ndarray,
    dq: np.ndarray,
    ec: np.ndarray,
    cahk_rel: np.ndarray,
    tpl: torch.Tensor,
    device: torch.device,
    med6: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    v0, feats_full = _extract_star_v0_feats(extractor, f, s, dq, ec, tpl, device)
    f6 = feats_full[:, list(V9_MOE_CLEAN_IDX)]
    if med6 is None:
        med6 = torch.median(f6, dim=0, keepdim=True).values
    f6_c = torch.clamp(f6 - med6, -10.0, 10.0)
    cahk_t = torch.from_numpy(cahk_rel[:, None]).to(device=device, dtype=torch.float32)
    f7 = torch.cat([f6_c, cahk_t], dim=-1)
    z_val = float(np.clip((float((1.0 - tpl).mean().item()) - 0.12) / 0.05, -2.5, 2.5))
    z_t = torch.full((f7.shape[0],), z_val, device=device, dtype=torch.float32)
    snr_t = torch.from_numpy(np.clip(ec[:, 3], 10.0, 600.0).astype(np.float32)).to(device)
    return v0, f7, z_t, snr_t, med6


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & benchmark PRISM-RV v9.5 (+Ca II H&K, 24 params).")
    parser.add_argument("--data-root", type=Path, default=Path("data"), help="Root directory containing staged datasets.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints", help="Directory to save checkpoint & summary.")
    parser.add_argument("--gate-cahk-during-train", action="store_true", help="Apply blue-order Ca II H&K SNR gate during training (default: inference-only).")
    args = parser.parse_args()

    data_root = args.data_root
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    loaded_harps: list[tuple[str, Path, RVMemmapStore]] = []
    common_orders: set[int] | None = None
    for sub, sid in QUIET_COHORT_SOURCES:
        p = data_root / sub / sid
        if not (p / "manifest.json").exists():
            continue
        st = RVMemmapStore(p)
        _, _, _, g_ord = load_clean_orders(st)
        common_orders = set(g_ord) if common_orders is None else (common_orders & set(g_ord))
        loaded_harps.append((sid, p, st))

    if not loaded_harps or not common_orders:
        raise FileNotFoundError(f"No staged HARPS cohort datasets found under {data_root}. Pass --data-root.")
    keep_orders = sorted(common_orders)[:15]
    n_orders = len(keep_orders)
    ref_grid = loaded_harps[0][2].grid
    dummy_tpl = torch.ones(n_orders, int(ref_grid.num_pixels), dtype=torch.float32)
    extractor = PhysicsInvariantRVModel(ref_grid, dummy_tpl, num_orders=n_orders, hidden_dim=0).to(device)

    print(f"Loading Ca II H&K & extracting 7-D features for {len(loaded_harps)} HARPS stars + Sun...", flush=True)
    tr_harps, va_harps, te_harps = [], [], []
    for sid, p, st in loaded_harps:
        bjd = np.asarray(st.bjd, dtype=np.float64)
        try:
            splits = make_time_disjoint_splits(bjd, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
        except ValueError:
            continue
        cahk_raw, cahk_snr = _backfill_cahk_for_star(data_root, p, sid, bjd)
        f_all = np.array(st.flux_obs[:, keep_orders, :], dtype=np.float32, copy=True)
        s_all = np.array(st.sigma_flux[:, keep_orders, :], dtype=np.float32, copy=True)
        dq_all = np.array(st.dq_mask[:, keep_orders, :], dtype=np.float32, copy=True)
        for o_i in range(n_orders):
            med_s = float(np.median(s_all[:, o_i, :]))
            s_all[:, o_i, :] = np.maximum(s_all[:, o_i, :], max(1e-4, 0.25 * med_s))
        ec_all = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

        tpl_init = compute_template(f_all[splits.train], dq_all[splits.train]).unsqueeze(0).to(device)
        v0_init, _ = _extract_star_v0_feats(extractor, f_all, s_all, dq_all, ec_all, tpl_init, device)
        v0_np = v0_init.cpu().numpy()
        fiber_target = np.zeros_like(bjd, dtype=np.float64)
        pre, post = bjd < 2457170.0, bjd >= 2457170.0
        tr_mask = np.isin(np.arange(bjd.size), splits.train)
        if np.any(pre & tr_mask) and np.any(post & tr_mask):
            fiber_target[pre] = float(np.median(v0_np[pre & tr_mask]))
            fiber_target[post] = float(np.median(v0_np[post & tr_mask]))
        else:
            fiber_target[:] = float(np.median(v0_np[splits.train]))

        tr_resid = v0_np[splits.train] - fiber_target[splits.train]
        mad = max(1.4826 * float(np.median(np.abs(tr_resid))), 1.0)
        good_tr = splits.train[np.abs(tr_resid) <= 5.0 * mad]
        if good_tr.size < 4:
            good_tr = splits.train

        tpl_star = compute_template(f_all[good_tr], dq_all[good_tr]).unsqueeze(0).to(device)
        cahk_rel = compute_relative_cahk(
            cahk_raw, bjd.size, ref_idx=good_tr, cahk_snr=(cahk_snr if args.gate_cahk_during_train else None)
        )
        _, _, _, _, med6 = _extract_7d(extractor, f_all[good_tr], s_all[good_tr], dq_all[good_tr], ec_all[good_tr], cahk_rel[good_tr], tpl_star, device)
        v0_all, f7_all, z_all, snr_all, _ = _extract_7d(extractor, f_all, s_all, dq_all, ec_all, cahk_rel, tpl_star, device, med6=med6)
        v0_all_np = v0_all.cpu().numpy()
        tr_gm = np.isin(np.arange(bjd.size), good_tr)
        if np.any(pre & tr_gm) and np.any(post & tr_gm):
            fiber_target[pre] = float(np.median(v0_all_np[pre & tr_gm]))
            fiber_target[post] = float(np.median(v0_all_np[post & tr_gm]))
        else:
            fiber_target[:] = float(np.median(v0_all_np[good_tr]))

        for bucket, idx in ((tr_harps, good_tr), (va_harps, splits.val), (te_harps, splits.test)):
            bucket.append(
                {
                    "star_id": sid,
                    "grid": st.grid,
                    "v0": v0_all[idx],
                    "f7": f7_all[idx],
                    "z": z_all[idx],
                    "snr": snr_all[idx],
                    "rv_target": torch.from_numpy(fiber_target[idx]).to(device),
                    "bjd": bjd[idx],
                    "flux_np": f_all[idx],
                    "sig_np": s_all[idx],
                    "dq_np": dq_all[idx],
                    "ec_np": ec_all[idx],
                    "cahk_raw": cahk_raw[idx],
                    "cahk_snr": cahk_snr[idx],
                    "tpl": tpl_star,
                }
            )

    solar_dir = data_root / "harpsn_solar_10yr" / "Sun"
    st_sun = RVMemmapStore(solar_dir)
    meta_sun = np.load(solar_dir / "solar_metadata.npz", allow_pickle=True)
    dace_smw = np.asarray(meta_sun["dace_smw"], dtype=np.float64)

    f_sun, s_sun, dq_sun, _ = load_clean_orders(st_sun)
    f_sun, s_sun, dq_sun = f_sun[:, :n_orders], s_sun[:, :n_orders], dq_sun[:, :n_orders]
    for o_i in range(n_orders):
        med_s = float(np.median(s_sun[:, o_i, :]))
        s_sun[:, o_i, :] = np.maximum(s_sun[:, o_i, :], max(1e-4, 0.25 * med_s))
    bjd_sun = np.asarray(st_sun.bjd, dtype=np.float64)
    ec_sun = np.stack([st_sun.berv_km_s, st_sun.lsf_fwhm_km_s, st_sun.airmass, st_sun.order_snr], axis=-1).astype(np.float32)
    sp_sun = make_time_disjoint_splits(bjd_sun, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
    tpl_sun = compute_template(f_sun[sp_sun.train], dq_sun[sp_sun.train]).unsqueeze(0).to(device)
    cahk_sun_rel = compute_relative_cahk(dace_smw, bjd_sun.size, ref_idx=sp_sun.train)
    _, _, _, _, med6_sun = _extract_7d(extractor, f_sun[sp_sun.train], s_sun[sp_sun.train], dq_sun[sp_sun.train], ec_sun[sp_sun.train], cahk_sun_rel[sp_sun.train], tpl_sun, device)
    v0_sun, f7_sun, z_sun, snr_sun, _ = _extract_7d(extractor, f_sun, s_sun, dq_sun, ec_sun, cahk_sun_rel, tpl_sun, device, med6=med6_sun)
    tgt_sun = torch.full_like(v0_sun, float(torch.median(v0_sun[sp_sun.train]).item()))

    h_v0 = torch.cat([d["v0"] for d in tr_harps], dim=0)
    h_f7 = torch.cat([d["f7"] for d in tr_harps], dim=0)
    h_z = torch.cat([d["z"] for d in tr_harps], dim=0)
    h_snr = torch.cat([d["snr"] for d in tr_harps], dim=0)
    h_tgt = torch.cat([d["rv_target"] for d in tr_harps], dim=0)

    s_v0, s_f7, s_z, s_snr, s_tgt = v0_sun[sp_sun.train], f7_sun[sp_sun.train], z_sun[sp_sun.train], snr_sun[sp_sun.train], tgt_sun[sp_sun.train]
    f_scale = torch.clamp(torch.cat([h_f7, s_f7], dim=0).std(dim=0, keepdim=True), min=1e-3)

    moe = BoundedMoELinearRV(n_features=7, n_experts=3).to(device)
    n_params = sum(p.numel() for p in moe.parameters() if p.requires_grad)
    best_obj, best_state, best_cfg = float("inf"), None, None

    for alpha in (0.005, 0.02, 0.08, 0.25):
        for lam_diff in (0.05, 0.25, 1.0):
            with torch.no_grad():
                moe.expert_weights.zero_()
                moe.bias.zero_()
                moe.snr_slope_raw.fill_(1.0)
                moe.snr_shift.fill_(0.0)
            opt = torch.optim.LBFGS(moe.parameters(), lr=0.5, max_iter=120, line_search_fn="strong_wolfe")

            def closure() -> torch.Tensor:
                opt.zero_grad(set_to_none=True)
                dv_h = moe(h_f7 / f_scale, h_z, h_snr)
                dv_s = moe(s_f7 / f_scale, s_z, s_snr)
                loss_h = F.huber_loss(h_v0 - dv_h, h_tgt, delta=3.0)
                loss_s = F.huber_loss(s_v0 - dv_s, s_tgt, delta=2.0)
                w_mean = moe.expert_weights.mean(dim=0, keepdim=True)
                loss = 0.5 * loss_h + 0.5 * loss_s + float(alpha) * w_mean.square().sum() + float(lam_diff) * (moe.expert_weights - w_mean).square().sum() + 0.02 * (moe.snr_slope_raw.square() + moe.snr_shift.square())
                loss.backward()
                return loss

            opt.step(closure)
            with torch.no_grad():
                h_rmss = [
                    _clipped_rms(vb["bjd"], (vb["v0"] - moe(vb["f7"] / f_scale, vb["z"], vb["snr"])).cpu().numpy())
                    for vb in va_harps
                    if vb["bjd"].size >= 4
                ]
                h_val = float(np.median(h_rmss))
                s_val = _robust_rms((v0_sun[sp_sun.val] - moe(f7_sun[sp_sun.val] / f_scale, z_sun[sp_sun.val], snr_sun[sp_sun.val])).cpu().numpy())
                pen = max(0.0, (h_val - 1.925) * 10.0)
                obj = (h_val / 1.917) + (s_val / 2.492) + pen
                if obj < best_obj:
                    best_obj = obj
                    best_cfg = {"alpha": alpha, "lam_diff": lam_diff, "h_val": h_val, "s_val": s_val}
                    best_state = {k: v.detach().cpu().clone() for k, v in moe.state_dict().items()}

    assert best_state is not None and best_cfg is not None
    moe.load_state_dict(best_state)
    moe.eval()
    print(f"\nTrained PRISM-RV v9.5 (+Ca II H&K, {n_params} params): {best_cfg} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Benchmark 1: 10-year Solar Cycle 25
    with torch.no_grad():
        rv_sun_95 = (v0_sun - moe(f7_sun / f_scale, z_sun, snr_sun)).cpu().numpy()
    print(f"Benchmark 1 (Sun): val={_robust_rms(rv_sun_95[sp_sun.val]):.3f} | TEST={_robust_rms(rv_sun_95[sp_sun.test]):.3f} m/s", flush=True)

    # Benchmark 2: Quiet HARPS Standards (evaluated with blue-order Ca II H&K SNR gate + fiber centering)
    quiet_comp, wins_q = [], 0
    for tb, trb in zip(te_harps, tr_harps):
        if tb["bjd"].size < 5:
            continue
        tm = TemplateMatchingBaseline(tb["grid"]).fit(trb["flux_np"], trb["dq_np"])
        rv_s, _ = tm.predict(tb["flux_np"], tb["sig_np"], tb["dq_np"])
        rv_95 = moe.predict_star(
            extractor, f_scale, tb["flux_np"], tb["sig_np"], tb["dq_np"], tb["ec_np"],
            tb["tpl"], device, cahk_s_index=tb["cahk_raw"], cahk_snr=tb["cahk_snr"], bjd=tb["bjd"],
        )
        rms_s, rms_95 = _clipped_rms(tb["bjd"], rv_s), _clipped_rms(tb["bjd"], rv_95)
        wins_q += int(rms_95 < rms_s)
        quiet_comp.append({"star_id": tb["star_id"], "serval_rms": rms_s, "v95_rms": rms_95})
    med_s = float(np.median([r["serval_rms"] for r in quiet_comp]))
    med_95 = float(np.median([r["v95_rms"] for r in quiet_comp]))
    print(f"Benchmark 2 (Quiet HARPS): SERVAL={med_s:.3f} | v9.5={med_95:.3f} m/s (wins={wins_q}/{len(quiet_comp)})", flush=True)

    # Benchmark 3: 6 Unseen Real Exoplanet Hosts
    host_comp, wins_h = [], 0
    for sub, sid, _m_star in UNSEEN_PLANET_HOSTS:
        p = data_root / sub / sid
        if not (p / "manifest.json").exists():
            continue
        st = RVMemmapStore(p)
        f, s, dq, _ = load_clean_orders(st)
        f, s, dq = f[:, :n_orders], s[:, :n_orders], dq[:, :n_orders]
        bjd = np.asarray(st.bjd, dtype=np.float64)
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
        cahk_raw, cahk_snr = _backfill_cahk_for_star(data_root, p, sid, bjd)

        tm = TemplateMatchingBaseline(st.grid).fit(f, dq)
        rv_s, _ = tm.predict(f, s, dq)
        tpl_h = compute_template(f, dq).unsqueeze(0).to(device)
        rv_95 = moe.predict_star(
            extractor, f_scale, f, s, dq, ec, tpl_h, device,
            cahk_s_index=cahk_raw, cahk_snr=cahk_snr, bjd=bjd,
        )
        es = _iterative_planet_search(bjd, rv_s)
        e95 = _iterative_planet_search(bjd, rv_95)
        wins_h += int(e95["resid_rms_m_s"] < es["resid_rms_m_s"])
        host_comp.append({"star_id": sid, "serval_resid": es["resid_rms_m_s"], "v95_resid": e95["resid_rms_m_s"], "serval_fap": es["gls_fap"], "v95_fap": e95["gls_fap"]})
        print(f"  {sid:12s} | SERVAL={es['resid_rms_m_s']:.3f} | v9.5={e95['resid_rms_m_s']:.3f}", flush=True)
    print(f"Benchmark 3 (Hosts): wins={wins_h}/{len(host_comp)}", flush=True)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"moe": best_state, "f_scale": f_scale.cpu(), "clean_idx": list(V9_MOE_CLEAN_IDX), "uses_cahk": True}, out_dir / "prism_rv_v95_cahk.pt")
    (out_dir / "v95_summary.json").write_text(
        json.dumps(
            {
                "trainable_params": n_params,
                "best_cfg": best_cfg,
                "solar": {"val": _robust_rms(rv_sun_95[sp_sun.val]), "test": _robust_rms(rv_sun_95[sp_sun.test])},
                "quiet": {"serval": med_s, "v95": med_95, "wins": f"{wins_q}/{len(quiet_comp)}", "details": quiet_comp},
                "hosts": {"wins": f"{wins_h}/{len(host_comp)}", "details": host_comp},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved PRISM-RV v9.5 (+Ca II H&K) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
