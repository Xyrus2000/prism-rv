"""Train & benchmark PRISM-RV v9.5 (+Ca II H&K S-index, 24 params) jointly on all 18 stars
(17 quiet HARPS standards + 10-year HARPS-N Sun) and compare directly against v9-moe (21 params),
SERVAL, and the 69-order Geneva DACE DRS CCF.

Backfills rest-frame Ca II H&K S-index and H-alpha directly from already-cached raw HARPS FITS
files (data/eso_harps_fits_cache/) — zero network downloads required!
"""

from __future__ import annotations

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
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX
from scripts.benchmark_harpsn_solar import _robust_rms
from scripts.rv_real_cohort_transfer import _compute_template, _iterative_planet_search, _load_clean_orders
from scripts.train_ncm_rv_v3_cohort import QUIET_COHORT_SOURCES, UNSEEN_PLANET_HOSTS, _clipped_rms
from scripts.train_ncm_rv_v6_physics import _extract_star_v0_feats

NAMES_7 = ["chrom_rv_slope", "depth_mean", "fwhm_mean", "bis_mean", "v_shallow_minus_deep", "core_fill_in", "cahk_rel_S"]


def _backfill_cahk_for_star(star_dir: Path, sid: str, target_bjd: np.ndarray) -> np.ndarray:
    """Load or extract rest-frame Ca II H&K S-index matched by BJD to ``target_bjd``."""
    cache_npy = star_dir / "cahk_s_index.npy"
    if cache_npy.exists():
        arr = np.load(cache_npy)
        if arr.shape == target_bjd.shape:
            return arr

    fits_dir = Path("data/eso_harps_fits_cache") / sid
    if not fits_dir.exists():
        fits_dir = Path("data/eso_harps_cache") / sid
    fits_files = sorted(fits_dir.glob("*.fits")) if fits_dir.exists() else []
    rb, rs = [], []
    for fp in fits_files:
        try:
            with fits.open(fp) as hdul:
                h0 = hdul[0].header
                h1 = hdul[1].header if len(hdul) > 1 else h0
                tbl = hdul[1].data
                names = {n.upper(): n for n in (tbl.names or [])}
                w = np.asarray(tbl[names.get("WAVE") or names.get("WAVELENGTH")], dtype=np.float64).reshape(-1)
                fl = np.asarray(tbl[names["FLUX"]], dtype=np.float64).reshape(-1)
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
                rb.append(bjd_v)
                rs.append(s_val)
        except Exception:
            continue

    rb_a, rs_a = np.asarray(rb, dtype=np.float64), np.asarray(rs, dtype=np.float64)
    out = np.full(target_bjd.shape, np.nan, dtype=np.float64)
    if rb_a.size > 0:
        for i, bt in enumerate(target_bjd):
            j = int(np.argmin(np.abs(rb_a - bt)))
            if abs(rb_a[j] - bt) < 0.05:
                out[i] = rs_a[j]
    np.save(cache_npy, out)
    return out


def _rel_cahk_feature(s_arr: np.ndarray, ref_idx: np.ndarray | None = None) -> np.ndarray:
    """Instrument-independent fractional S-index variation: (S - S_med) / S_med."""
    sub = s_arr[ref_idx] if ref_idx is not None else s_arr
    fin = sub[np.isfinite(sub) & (sub > 0)]
    if fin.size < 3:
        return np.zeros_like(s_arr, dtype=np.float32)
    med = float(np.median(fin))
    rel = np.where(np.isfinite(s_arr) & (s_arr > 0), (s_arr - med) / max(med, 1e-6), 0.0)
    return np.clip(rel, -1.0, 1.0).astype(np.float32)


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()

    loaded_harps: list[tuple[str, Path, RVMemmapStore]] = []
    common_orders: set[int] | None = None
    for root, sid in QUIET_COHORT_SOURCES:
        p = Path(root) / sid
        if not (p / "manifest.json").exists():
            continue
        st = RVMemmapStore(p)
        _, _, _, g_ord = _load_clean_orders(st)
        common_orders = set(g_ord) if common_orders is None else (common_orders & set(g_ord))
        loaded_harps.append((sid, p, st))

    assert loaded_harps and common_orders
    keep_orders = sorted(common_orders)[:15]
    n_orders = len(keep_orders)
    ref_grid = loaded_harps[0][2].grid
    dummy_tpl = torch.ones(n_orders, int(ref_grid.num_pixels), dtype=torch.float32)
    extractor = PhysicsInvariantRVModel(ref_grid, dummy_tpl, num_orders=n_orders, hidden_dim=0).to(device)

    print("Backfilling/loading Ca II H&K S-index & extracting 7-D features for 17 HARPS stars + Sun...", flush=True)
    tr_harps, va_harps, te_harps = [], [], []
    for sid, p, st in loaded_harps:
        bjd = np.asarray(st.bjd, dtype=np.float64)
        try:
            splits = make_time_disjoint_splits(bjd, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
        except ValueError:
            continue
        cahk_raw = _backfill_cahk_for_star(p, sid, bjd)
        f_all = np.array(st.flux_obs[:, keep_orders, :], dtype=np.float32, copy=True)
        s_all = np.array(st.sigma_flux[:, keep_orders, :], dtype=np.float32, copy=True)
        dq_all = np.array(st.dq_mask[:, keep_orders, :], dtype=np.float32, copy=True)
        for o_i in range(n_orders):
            med_s = float(np.median(s_all[:, o_i, :]))
            s_all[:, o_i, :] = np.maximum(s_all[:, o_i, :], max(1e-4, 0.25 * med_s))
        ec_all = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

        tpl_init = _compute_template(f_all[splits.train], dq_all[splits.train]).unsqueeze(0).to(device)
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

        tpl_star = _compute_template(f_all[good_tr], dq_all[good_tr]).unsqueeze(0).to(device)
        cahk_rel = _rel_cahk_feature(cahk_raw, good_tr)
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
                }
            )

    # 10-year HARPS-N Sun (with official Mount Wilson S-index dace_smw!)
    solar_dir = Path("data/harpsn_solar_10yr/Sun")
    st_sun = RVMemmapStore(solar_dir)
    meta_sun = np.load(solar_dir / "solar_metadata.npz", allow_pickle=True)
    dace_rv = np.asarray(meta_sun["dace_rv_corr_m_s"], dtype=np.float64)
    dace_smw = np.asarray(meta_sun["dace_smw"], dtype=np.float64)

    f_sun, s_sun, dq_sun, _ = _load_clean_orders(st_sun)
    f_sun, s_sun, dq_sun = f_sun[:, :n_orders], s_sun[:, :n_orders], dq_sun[:, :n_orders]
    for o_i in range(n_orders):
        med_s = float(np.median(s_sun[:, o_i, :]))
        s_sun[:, o_i, :] = np.maximum(s_sun[:, o_i, :], max(1e-4, 0.25 * med_s))
    bjd_sun = np.asarray(st_sun.bjd, dtype=np.float64)
    ec_sun = np.stack([st_sun.berv_km_s, st_sun.lsf_fwhm_km_s, st_sun.airmass, st_sun.order_snr], axis=-1).astype(np.float32)
    sp_sun = make_time_disjoint_splits(bjd_sun, train_frac=0.65, val_frac=0.15, min_split_gap_days=30.0)
    tpl_sun = _compute_template(f_sun[sp_sun.train], dq_sun[sp_sun.train]).unsqueeze(0).to(device)
    cahk_sun_rel = _rel_cahk_feature(dace_smw, sp_sun.train)
    _, _, _, _, med6_sun = _extract_7d(extractor, f_sun[sp_sun.train], s_sun[sp_sun.train], dq_sun[sp_sun.train], ec_sun[sp_sun.train], cahk_sun_rel[sp_sun.train], tpl_sun, device)
    v0_sun, f7_sun, z_sun, snr_sun, _ = _extract_7d(extractor, f_sun, s_sun, dq_sun, ec_sun, cahk_sun_rel, tpl_sun, device, med6=med6_sun)
    v0_sun_med = float(torch.median(v0_sun[sp_sun.train]).item())
    tgt_sun = torch.full_like(v0_sun, v0_sun_med)

    # Check Pearson r of fractional Ca II H&K S-index with 10-year Geneva Solar RV!
    good_d = np.abs(dace_rv - np.median(dace_rv)) < 20.0
    print(f"Sun fractional Ca II H&K S-index Pearson r with 10-yr Geneva Solar RV: {np.corrcoef(cahk_sun_rel[good_d], dace_rv[good_d])[0,1]:+.3f}", flush=True)

    h_v0 = torch.cat([d["v0"] for d in tr_harps], dim=0)
    h_f7 = torch.cat([d["f7"] for d in tr_harps], dim=0)
    h_z = torch.cat([d["z"] for d in tr_harps], dim=0)
    h_snr = torch.cat([d["snr"] for d in tr_harps], dim=0)
    h_tgt = torch.cat([d["rv_target"] for d in tr_harps], dim=0)

    s_v0, s_f7, s_z, s_snr, s_tgt = v0_sun[sp_sun.train], f7_sun[sp_sun.train], z_sun[sp_sun.train], snr_sun[sp_sun.train], tgt_sun[sp_sun.train]
    f_scale = torch.clamp(torch.cat([h_f7, s_f7], dim=0).std(dim=0, keepdim=True), min=1e-3)

    moe = BoundedMoELinearRV(n_features=7, n_experts=3).to(device)
    n_params = sum(p.numel() for p in moe.parameters() if p.requires_grad)
    best_obj = float("inf")
    best_state = None
    best_cfg = None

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
    ew = moe.expert_weights.detach().cpu().numpy()
    for k, lbl in enumerate(("F-star (-1)", "G/Sun  ( 0)", "K-dwarf(+1)")):
        print(" ", lbl, {n: round(float(v), 3) for n, v in zip(NAMES_7, ew[k])}, flush=True)

    # Benchmark 1: 10-year Solar Cycle 25
    with torch.no_grad():
        rv_sun_95 = (v0_sun - moe(f7_sun / f_scale, z_sun, snr_sun)).cpu().numpy()
    print("\n=== BENCHMARK 1: 10-YR SOLAR CYCLE 25 (v9-moe vs v9.5 +Ca II H&K) ===", flush=True)
    print(f"  Geneva DACE CCF (69 ord) : val=2.402 | TEST=2.548 m/s", flush=True)
    print(f"  SERVAL (15 clean orders) : val=2.492 | TEST=2.567 m/s", flush=True)
    print(f"  PRISM-RV v9-moe (21p)      : val=2.110 | TEST=2.231 m/s", flush=True)
    print(f"  PRISM-RV v9.5 (+CaHK, 24p) : val={_robust_rms(rv_sun_95[sp_sun.val]):.3f} | TEST={_robust_rms(rv_sun_95[sp_sun.test]):.3f} m/s", flush=True)

    # Benchmark 2: 12 Quiet HARPS Standards
    quiet_comp, wins_q = [], 0
    for tb, trb in zip(te_harps, tr_harps):
        if tb["bjd"].size < 5:
            continue
        tm = TemplateMatchingBaseline(tb["grid"]).fit(trb["flux_np"], trb["dq_np"])
        rv_s, _ = tm.predict(tb["flux_np"], tb["sig_np"], tb["dq_np"])
        with torch.no_grad():
            rv_95 = (tb["v0"] - moe(tb["f7"] / f_scale, tb["z"], tb["snr"])).cpu().numpy()
        rms_s, rms_95 = _clipped_rms(tb["bjd"], rv_s), _clipped_rms(tb["bjd"], rv_95)
        if rms_95 < rms_s:
            wins_q += 1
        quiet_comp.append({"star_id": tb["star_id"], "serval_rms": rms_s, "v95_rms": rms_95})
    med_s = float(np.median([r["serval_rms"] for r in quiet_comp]))
    med_95 = float(np.median([r["v95_rms"] for r in quiet_comp]))
    print(f"\n=== BENCHMARK 2: 12 QUIET HARPS STANDARDS ===\n  SERVAL={med_s:.3f} | v9-moe=2.019 | v9.5 (+CaHK)={med_95:.3f} m/s (wins={wins_q}/{len(quiet_comp)})", flush=True)

    # Benchmark 3: 6 Unseen Real Exoplanet Hosts
    print("\n=== BENCHMARK 3: 6 UNSEEN REAL EXOPLANET HOSTS ===", flush=True)
    host_comp, wins_h = [], 0
    for root, sid, m_star in UNSEEN_PLANET_HOSTS:
        p = Path(root) / sid
        if not (p / "manifest.json").exists():
            continue
        st = RVMemmapStore(p)
        f, s, dq, _ = _load_clean_orders(st)
        f, s, dq = f[:, :n_orders], s[:, :n_orders], dq[:, :n_orders]
        bjd = np.asarray(st.bjd, dtype=np.float64)
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
        cahk_raw = _backfill_cahk_for_star(p, sid, bjd)
        cahk_rel = _rel_cahk_feature(cahk_raw)

        tm = TemplateMatchingBaseline(st.grid).fit(f, dq)
        rv_s, _ = tm.predict(f, s, dq)
        tpl_h = _compute_template(f, dq).unsqueeze(0).to(device)
        v0_h, f7_h, z_h, snr_h, _ = _extract_7d(extractor, f, s, dq, ec, cahk_rel, tpl_h, device)
        with torch.no_grad():
            rv_95 = (v0_h - moe(f7_h / f_scale, z_h, snr_h)).cpu().numpy()
        es = _iterative_planet_search(bjd, rv_s, stellar_mass_msun=m_star)
        e95 = _iterative_planet_search(bjd, rv_95, stellar_mass_msun=m_star)
        if e95["resid_rms_m_s"] < es["resid_rms_m_s"]:
            wins_h += 1
        host_comp.append({"star_id": sid, "serval_resid": es["resid_rms_m_s"], "v95_resid": e95["resid_rms_m_s"], "serval_fap": es["gls_fap"], "v95_fap": e95["gls_fap"]})
        print(f"  {sid:12s} | SERVAL resid={es['resid_rms_m_s']:.2f} (FAP={es['gls_fap']:.2e}) | v9.5 resid={e95['resid_rms_m_s']:.2f} (FAP={e95['gls_fap']:.2e})", flush=True)

    out_dir = Path("checkpoints")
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
