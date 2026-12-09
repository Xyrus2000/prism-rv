"""Separate Gaia-DR4-stratified EPRV benchmark suite for pretrained PRISM-RV.

Selects and downloads a fresh HARPS cohort across three Gaia-DR4-vetted categories:
  1. ``known_hosts``: Confirmed exoplanet hosts from NASA Exoplanet Archive + ESO HARPS.
  2. ``quiets``: Low-activity, single-star standards (Gaia DR4 RUWE <= 1.15, NSS == 0).
  3. ``unknowns``: Unconfirmed HARPS targets passing NASA + SIMBAD + Gaia DR4 vetting.

Evaluates pretrained ``PRISM-RV v9.5`` (+Ca II H&K) and ``PRISM-RV v9-moe`` against
``SERVAL``, ``LBL``, ``CCF_Linear_Decorr``, ``SCALPELS``, ``FF_Prime``, and ``YARARA_Lite``,
and writes ``benchmark_results.json`` and ``BENCHMARK_REPORT.md``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import requests
import torch

from benchmarks.methods import (
    CCFLinearDecorrMethod,
    FFPrimeMethod,
    LineByLineMethod,
    SCALPELSMethod,
    YARARALiteMethod,
    compute_multiorder_ccf_and_indicators,
)
from benchmarks.run_benchmarks import _load_models, iterative_planet_search, robust_rms
from prism_rv import HARPS, LogLambdaGridSpec, TemplateMatchingBaseline
from prism_rv.data.eso_harps import (
    CohortTarget,
    ESO_TAP_SYNC_URL,
    download_eso_dp_id,
    query_eso_harps_spectra,
    select_well_spaced_epochs,
    stage_eso_harps_star,
)
from prism_rv.data.gaia_dr4 import query_gaia_dr4_source, vet_gaia_dr4_astrometry
from prism_rv.data.splits import make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.model import PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX
from prism_rv.preprocess import load_clean_orders
from scripts.hunt_exoplanets import (
    check_nasa_exoplanet_archive,
    is_sharp_lined_gk_dwarf,
    query_simbad_star_info,
)

# Stars already used in the main benchmark suite (excluded so this suite is fresh)
_MAIN_BENCHMARK_EXCLUDE = {
    "HD_109200", "HD125184", "HD3823", "HD73524", "HD53705", "HD108309",
    "HD97343", "HD65907", "HD102438", "HD78429", "HD98281", "HD4307",
    "HD_10180", "HD_69830", "HD_40307", "HD_157172", "HD114853", "HD38858",
    "HD125881", "HD_125881",
}


def _query_eso_harps_pool(*, min_obs: int = 45, max_obs: int = 240, min_snr: float = 65.0) -> list[dict[str, Any]]:
    adql = (
        "SELECT TOP 250 target_name, COUNT(*) AS n_obs, AVG(s_ra) AS ra, AVG(s_dec) AS dec, "
        "MIN(t_min) AS t0, MAX(t_min) AS t1, AVG(snr) AS snr_avg "
        "FROM ivoa.ObsCore "
        "WHERE instrument_name='HARPS' AND dataproduct_type='spectrum' "
        f"AND snr >= {float(min_snr)} AND (target_name LIKE 'HD%' OR target_name LIKE 'GJ%' OR target_name LIKE 'HIP%') "
        "GROUP BY target_name "
        f"HAVING COUNT(*) >= {int(min_obs)} AND COUNT(*) <= {int(max_obs)}"
    )
    resp = requests.get(
        ESO_TAP_SYNC_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
        timeout=90.0,
    )
    resp.raise_for_status()
    pool = []
    for row in resp.json()["data"]:
        name, n_obs, ra, dec, t0, t1, snr_avg = row
        span = float(t1) - float(t0)
        if span < 500.0:
            continue
        star_id = str(name).strip().replace(" ", "_")
        if star_id in _MAIN_BENCHMARK_EXCLUDE or star_id.replace("_", "") in _MAIN_BENCHMARK_EXCLUDE:
            continue
        pool.append(
            {
                "star_id": star_id,
                "target_name": str(name).strip(),
                "ra_deg": float(ra),
                "dec_deg": float(dec),
                "n_obs_eso": int(n_obs),
                "span_days": span,
                "snr_avg": float(snr_avg),
            }
        )
    pool.sort(key=lambda r: r["snr_avg"] * min(r["span_days"], 2500.0), reverse=True)
    return pool


def build_gaia_dr4_cohort(
    out_json: Path,
    *,
    per_category: int = 3,
    min_obs: int = 45,
) -> dict[str, list[dict[str, Any]]]:
    """Select ``per_category`` targets each for ``known_hosts``, ``quiets``, and ``unknowns``."""
    print("Querying ESO Phase 3 TAP for fresh HARPS targets...", flush=True)
    pool = _query_eso_harps_pool(min_obs=min_obs)
    print(f"Found {len(pool)} candidate ESO HARPS stars. Cross-matching NASA + SIMBAD + Gaia DR4...", flush=True)

    cohort: dict[str, list[dict[str, Any]]] = {"known_hosts": [], "quiets": [], "unknowns": []}
    seen_coords: list[tuple[float, float]] = []

    for item in pool:
        if all(len(v) >= per_category for v in cohort.values()):
            break
        ra_f, dec_f = item["ra_deg"], item["dec_deg"]
        if any(abs(ra_f - r0) < 0.05 and abs(dec_f - d0) < 0.05 for r0, d0 in seen_coords):
            continue
        seen_coords.append((ra_f, dec_f))

        simbad = query_simbad_star_info(ra_f, dec_f)
        keep, est_mass, _reason = is_sharp_lined_gk_dwarf(simbad["sp_type"], simbad["otype"])
        if not keep:
            continue

        gaia_src = query_gaia_dr4_source(ra_f, dec_f)
        gaia_vet = vet_gaia_dr4_astrometry(gaia_src, max_ruwe=1.4)
        if not gaia_vet["available"] or not gaia_vet["is_single_star_ok"]:
            continue

        known = check_nasa_exoplanet_archive(ra_f, dec_f)
        entry = {
            **item,
            "simbad_id": simbad["main_id"],
            "sp_type": simbad["sp_type"],
            "stellar_mass_msun": float(est_mass),
            "known_planets_nasa": known,
            "gaia_dr4": gaia_src.to_dict() if gaia_src is not None else None,
            "gaia_dr4_vetting": gaia_vet,
        }

        if known and len(cohort["known_hosts"]) < per_category:
            entry["category"] = "known_hosts"
            cohort["known_hosts"].append(entry)
            print(f"  [known_host #{len(cohort['known_hosts'])}] {item['star_id']:12s} | RUWE={gaia_src.ruwe:.3f} | planets={known[:2]}", flush=True)
        elif not known:
            ruwe_val = gaia_src.ruwe if gaia_src and gaia_src.ruwe is not None else 9.9
            if ruwe_val <= 1.15 and len(cohort["quiets"]) < per_category:
                entry["category"] = "quiets"
                cohort["quiets"].append(entry)
                print(f"  [quiet      #{len(cohort['quiets'])}] {item['star_id']:12s} | RUWE={ruwe_val:.3f} | NSS={gaia_src.non_single_star}", flush=True)
            elif len(cohort["unknowns"]) < per_category:
                entry["category"] = "unknowns"
                cohort["unknowns"].append(entry)
                print(f"  [unknown    #{len(cohort['unknowns'])}] {item['star_id']:12s} | RUWE={ruwe_val:.3f} | NSS={gaia_src.non_single_star}", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    return cohort


def _stage_target(entry: dict[str, Any], data_dir: Path, cache_dir: Path, grid: LogLambdaGridSpec, max_epochs: int) -> Path | None:
    sid = entry["star_id"]
    star_dir = data_dir / sid
    if (star_dir / "manifest.json").exists():
        return star_dir
    rows = query_eso_harps_spectra(entry["ra_deg"], entry["dec_deg"], min_snr=50.0, max_records=800, instrument_name="HARPS")
    chosen = select_well_spaced_epochs(rows, max_epochs=max_epochs, min_spacing_days=0.5)
    star_cache = cache_dir / sid
    fits_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(download_eso_dp_id, r["dp_id"], star_cache) for r in chosen]
        for fut in as_completed(futs):
            try:
                fits_paths.append(fut.result())
            except Exception:
                pass
    if len(fits_paths) < 18:
        print(f"  Skipping {sid}: only {len(fits_paths)} public FITS downloaded.", flush=True)
        return None
    ct = CohortTarget(sid, entry["ra_deg"], entry["dec_deg"], bool(entry["known_planets_nasa"]), None, None, entry["category"], float(entry.get("stellar_mass_msun", 1.0)))
    stage_eso_harps_star(ct, fits_paths, data_dir, grid=grid, num_orders=16)
    return star_dir


def _evaluate_star(star_dir: Path, category: str, models, device: torch.device) -> dict[str, Any]:
    m90, fs90, m95, fs95 = models
    st = RVMemmapStore(star_dir)
    f, sig, dq, _ = load_clean_orders(st)
    f, sig, dq = f[:, :15], sig[:, :15], dq[:, :15]
    for o_i in range(f.shape[1]):
        ms = float(np.median(sig[:, o_i, :]))
        sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * ms))
    bjd = np.asarray(st.bjd, dtype=np.float64)
    ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

    sp = make_time_disjoint_splits(bjd, train_frac=0.50, val_frac=0.10, min_split_gap_days=14.0)
    tr, te = sp.train, np.concatenate([sp.val, sp.test])
    if te.size < 6 or tr.size < 8:
        mid = f.shape[0] // 2
        tr, te = np.arange(mid), np.arange(mid, f.shape[0])

    # Baseline RVs
    tm = TemplateMatchingBaseline(st.grid).fit(f[tr], dq[tr])
    rv_s_tr, _ = tm.predict(f[tr], sig[tr], dq[tr])
    rv_s_te, _ = tm.predict(f[te], sig[te], dq[te])
    rv_s_all = np.concatenate([rv_s_tr, rv_s_te])

    lbl = LineByLineMethod(st.grid).fit(f[tr], dq[tr])
    rv_lbl_te = lbl.predict(f[te], sig[te], dq[te])
    rv_lbl_all = np.concatenate([lbl.predict(f[tr], sig[tr], dq[tr]), rv_lbl_te])

    ccf_ord = [0, 3, 7, 11, 14]
    tpl_ccf = np.median(f[tr][:, ccf_ord, :], axis=0)
    ind_tr = compute_multiorder_ccf_and_indicators(f[tr][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[tr][:, ccf_ord, :])
    ind_te = compute_multiorder_ccf_and_indicators(f[te][:, ccf_ord, :], tpl_ccf, st.grid, dq_mask=dq[te][:, ccf_ord, :])

    ccf_m = CCFLinearDecorrMethod(st.grid).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
    rv_ccf_te = ccf_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
    rv_ccf_all = np.concatenate([ccf_m.predict(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr), rv_ccf_te])

    sc_m = SCALPELSMethod(st.grid, n_components=4).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
    rv_sc_te = sc_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
    rv_sc_all = np.concatenate([sc_m.predict(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr), rv_sc_te])

    y_m = YARARALiteMethod(st.grid, n_components=4).fit(f[tr], rv_s_tr, dq[tr])
    rv_y_te = y_m.predict(f[te], rv_s_te, dq[te])
    rv_y_all = np.concatenate([y_m.predict(f[tr], rv_s_tr, dq[tr]), rv_y_te])

    cahk_path = star_dir / "cahk_s_index.npy"
    cahk_snr_path = star_dir / "cahk_snr.npy"
    cahk_all = np.asarray(np.load(cahk_path), dtype=np.float64) if cahk_path.exists() else None
    cahk_snr_all = np.asarray(np.load(cahk_snr_path), dtype=np.float64) if cahk_snr_path.exists() else None
    has_cahk = cahk_all is not None and int(np.sum(np.isfinite(cahk_all) & (cahk_all > 0.0))) >= 6

    ff_te = rv_s_te
    ff_all = rv_s_all
    if has_cahk and cahk_all is not None:
        ff_m = FFPrimeMethod(smooth_days=3.0).fit(bjd[tr], rv_s_tr, cahk_all[tr])
        ff_te = ff_m.predict(bjd[te], rv_s_te, cahk_all[te])
        ff_all = np.concatenate([ff_m.predict(bjd[tr], rv_s_tr, cahk_all[tr]), ff_te])

    # Pretrained zero-shot PRISM-RV
    tpl = torch.from_numpy(np.median(f[tr], axis=0)).float().unsqueeze(0).to(device)
    ext = PhysicsInvariantRVModel(st.grid, tpl[0].cpu(), num_orders=f.shape[1], hidden_dim=0, use_teff_conditioning=False, snr_gate_ref=0.0).to(device).eval()

    t0 = time.perf_counter()
    rv90_te = m90.predict_star(ext, fs90, f[te], sig[te], dq[te], ec[te], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, bjd=bjd[te])
    rv90_all = np.concatenate([m90.predict_star(ext, fs90, f[tr], sig[tr], dq[tr], ec[tr], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, bjd=bjd[tr]), rv90_te])
    t_prism90 = time.perf_counter() - t0

    t0 = time.perf_counter()
    rv95_te = m95.predict_star(
        ext, fs95, f[te], sig[te], dq[te], ec[te], tpl, device,
        clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=(cahk_all[te] if has_cahk and cahk_all is not None else None),
        cahk_snr=(cahk_snr_all[te] if has_cahk and cahk_snr_all is not None else None), bjd=bjd[te],
    )
    rv95_all = np.concatenate([
        m95.predict_star(
            ext, fs95, f[tr], sig[tr], dq[tr], ec[tr], tpl, device,
            clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=(cahk_all[tr] if has_cahk and cahk_all is not None else None),
            cahk_snr=(cahk_snr_all[tr] if has_cahk and cahk_snr_all is not None else None), bjd=bjd[tr],
        ),
        rv95_te,
    ])
    t_prism95 = time.perf_counter() - t0

    b_all = np.concatenate([bjd[tr], bjd[te]])
    preds_te = {
        "SERVAL": rv_s_te,
        "LBL": rv_lbl_te,
        "CCF_Linear_Decorr": rv_ccf_te,
        "SCALPELS": rv_sc_te,
        "FF_Prime": ff_te,
        "YARARA_Lite": rv_y_te,
        "PRISM_RV_v9_moe": rv90_te,
        "PRISM_RV_v95": rv95_te,
    }
    preds_all = {
        "SERVAL": rv_s_all,
        "LBL": rv_lbl_all,
        "CCF_Linear_Decorr": rv_ccf_all,
        "SCALPELS": rv_sc_all,
        "FF_Prime": ff_all,
        "YARARA_Lite": rv_y_all,
        "PRISM_RV_v9_moe": rv90_all,
        "PRISM_RV_v95": rv95_all,
    }

    metrics: dict[str, Any] = {
        "n_epochs": int(f.shape[0]),
        "n_train": int(tr.size),
        "n_test": int(te.size),
        "has_cahk": bool(has_cahk),
        "t_prism90_s": round(t_prism90, 3),
        "t_prism95_s": round(t_prism95, 3),
        "methods": {},
    }
    for name in preds_te:
        test_rms = robust_rms(preds_te[name])
        pw = iterative_planet_search(b_all, preds_all[name], max_planets=4 if category == "known_hosts" else 2)
        metrics["methods"][name] = {
            "test_rms_m_s": round(test_rms, 4),
            "prewhiten_resid_m_s": round(pw["resid_rms"], 4),
            "top_gls_fap": float(pw["fap"]),
        }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Gaia-DR4-stratified PRISM-RV benchmark suite.")
    parser.add_argument("--cohort-json", type=Path, default=REPO_ROOT / "benchmarks/results_gaia_dr4/cohort.json")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/gaia_dr4_benchmark")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data/eso_harps_fits_cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks/results_gaia_dr4")
    parser.add_argument("--per-category", type=int, default=3)
    parser.add_argument("--max-epochs", type=int, default=40)
    args = parser.parse_args()

    if args.cohort_json.exists():
        cohort = json.loads(args.cohort_json.read_text(encoding="utf-8"))
    else:
        cohort = build_gaia_dr4_cohort(args.cohort_json, per_category=args.per_category)

    device = torch.device("cpu")
    grid = LogLambdaGridSpec.from_instrument(HARPS, wave_min_angstrom=4200.0, wave_max_angstrom=6200.0, num_pixels=8192)
    models = _load_models(device)

    all_results: dict[str, list[dict[str, Any]]] = {"known_hosts": [], "quiets": [], "unknowns": []}
    for cat in ("known_hosts", "quiets", "unknowns"):
        print(f"\n=== Category: {cat} ===", flush=True)
        for entry in cohort.get(cat, []):
            sid = entry["star_id"]
            star_dir = _stage_target(entry, args.data_dir, args.cache_dir, grid, args.max_epochs)
            if star_dir is None:
                continue
            m = _evaluate_star(star_dir, cat, models, device)
            rec = {"star_id": sid, "sp_type": entry.get("sp_type", ""), "gaia_dr4": entry.get("gaia_dr4"), **m}
            all_results[cat].append(rec)
            s_rms = m["methods"]["SERVAL"]["prewhiten_resid_m_s" if cat == "known_hosts" else "test_rms_m_s"]
            p95_rms = m["methods"]["PRISM_RV_v95"]["prewhiten_resid_m_s" if cat == "known_hosts" else "test_rms_m_s"]
            print(f"  {sid:12s} | n={m['n_epochs']:2d} | SERVAL={s_rms:.3f} m/s | PRISM-RV v9.5={p95_rms:.3f} m/s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "benchmark_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Build Markdown summary
    method_names = ["SERVAL", "LBL", "CCF_Linear_Decorr", "SCALPELS", "FF_Prime", "YARARA_Lite", "PRISM_RV_v9_moe", "PRISM_RV_v95"]
    lines = [
        "# Gaia-DR4-Stratified PRISM-RV Benchmark Report",
        "",
        "Fresh HARPS targets selected with Gaia DR4 astrometric/NSS vetting (`non_single_star = 0`, `RUWE <= 1.4`) across 3 categories.",
        "",
        "| Category | Metric | " + " | ".join(method_names) + " |",
        "|---|---|" + "|".join(["---:"] * len(method_names)) + "|",
    ]
    for cat in ("known_hosts", "quiets", "unknowns"):
        items = all_results[cat]
        if not items:
            continue
        key = "prewhiten_resid_m_s" if cat == "known_hosts" else "test_rms_m_s"
        label = "Pre-whitened Resid RMS (m/s)" if cat == "known_hosts" else "OOS Test RMS (m/s)"
        vals = [f"{float(np.median([x['methods'][m][key] for x in items])):.3f}" for m in method_names]
        lines.append(f"| `{cat}` ({len(items)}) | {label} | " + " | ".join(vals) + " |")

    (args.out_dir / "BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved Gaia DR4 benchmark report -> {args.out_dir / 'BENCHMARK_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
