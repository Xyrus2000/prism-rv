"""CLI to download (multithreaded) & stage ESO HARPS / ESPRESSO multi-order cohorts.

Ported and upgraded from ``ncm-rv/scripts/download_eso_harps_cohort.py`` for ``prism-rv``:
- Supports the default 8-star mixed benchmark cohort OR any custom ``--targets-json`` catalog.
- Supports multi-spectrograph staging (``HARPS`` and/or ``ESPRESSO``).
- Multithreaded downloads (``--workers``, default 12) + parallel FITS resampling/staging.
- Resumable via ``--skip-existing`` and offline re-staging via ``--use-cache-only``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from prism_rv.contracts import DatasetContract, HARPS, LogLambdaGridSpec
from prism_rv.data.eso_harps import (
    DEFAULT_MIXED_COHORT,
    CohortTarget,
    count_eso_harps_spectra,
    download_eso_dp_id,
    load_eso_harps_adp_fits,
    load_eso_harps_adp_fits_multiorder,
    query_eso_harps_spectra,
    select_well_spaced_epochs,
)
from prism_rv.data.streaming import write_rv_memmap_split


def _safe_id(name: str) -> str:
    return str(name).strip().replace(" ", "_").replace("-", "_")


def _load_targets_from_json(path: Path, default_instruments: list[str]) -> list[tuple[CohortTarget, list[str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("targets", raw.get("stars", []))
    out: list[tuple[CohortTarget, list[str]]] = []
    for item in raw:
        star_name = item.get("star_id") or item.get("star") or item.get("name")
        if not star_name:
            continue
        ra = float(item["ra_deg"] if "ra_deg" in item else item["ra"])
        dec = float(item["dec_deg"] if "dec_deg" in item else item["dec"])
        mass = float(item.get("stellar_mass_msun") or item.get("Mass") or 0.95)
        notes = str(item.get("notes") or f"{item.get('sp_full', item.get('SpType', ''))} logRHK={item.get('logRHK', '')}").strip()
        insts = item.get("instruments") or default_instruments
        if isinstance(insts, str):
            insts = [s.strip().upper() for s in insts.split(",") if s.strip()]
        else:
            insts = [str(s).strip().upper() for s in insts]
        target = CohortTarget(
            star_id=_safe_id(star_name),
            ra_deg=ra,
            dec_deg=dec,
            has_known_planet=bool(item.get("has_known_planet", False)),
            expected_period_days=item.get("expected_period_days"),
            expected_k_m_s=item.get("expected_k_m_s"),
            notes=notes,
            stellar_mass_msun=mass,
        )
        out.append((target, insts))
    return out


def stage_fits_parallel(
    target: CohortTarget,
    fits_files: list[Path],
    out_dir: Path,
    *,
    grid: LogLambdaGridSpec,
    num_orders: int = 16,
    instrument_name: str = "HARPS",
    stage_workers: int = 6,
) -> dict[str, Any]:
    """Parse and resample FITS files in parallel (scipy releases the GIL), then write memmap split."""
    def _load_one(fp: Path) -> dict[str, Any] | None:
        try:
            if num_orders > 1:
                return load_eso_harps_adp_fits_multiorder(fp, grid, num_orders=num_orders)
            return load_eso_harps_adp_fits(fp, grid)
        except Exception:
            return None

    records: list[dict[str, Any]] = []
    if stage_workers > 1 and len(fits_files) > 4:
        with ThreadPoolExecutor(max_workers=stage_workers) as pool:
            futs = [pool.submit(_load_one, fp) for fp in fits_files]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
    else:
        for fp in fits_files:
            rec = _load_one(fp)
            if rec is not None:
                records.append(rec)

    if not records:
        raise RuntimeError(f"No valid FITS records parsed for {target.star_id}")

    records.sort(key=lambda r: r["bjd"])
    flux_obs = np.stack([r["flux_obs"] for r in records], axis=0)
    sigma_flux = np.stack([r["sigma_flux"] for r in records], axis=0)
    dq_mask = np.stack([r["dq_mask"] for r in records], axis=0)
    bjd = np.array([r["bjd"] for r in records], dtype=np.float64)
    berv = np.array([r["berv_km_s"] for r in records], dtype=np.float64)
    lsf = np.array([r["lsf_fwhm_km_s"] for r in records], dtype=np.float64)
    airmass = np.array([r["airmass"] for r in records], dtype=np.float64)
    snr = np.array([r["order_snr"] for r in records], dtype=np.float64)
    drs_rv = np.array([r["drs_rv_m_s"] for r in records], dtype=np.float64)

    star_dir = Path(out_dir) / target.star_id
    write_rv_memmap_split(
        star_dir,
        split_name=target.star_id,
        instrument_name=instrument_name,
        grid=grid,
        flux_obs=flux_obs,
        sigma_flux=sigma_flux,
        dq_mask=dq_mask,
        bjd=bjd,
        berv_km_s=berv,
        lsf_fwhm_km_s=lsf,
        airmass=airmass,
        order_snr=snr,
        rv_true_m_s=np.zeros_like(bjd),
        contract=DatasetContract(min_split_gap_days=0.0),
    )
    np.save(star_dir / "drs_rv_m_s.npy", drs_rv)
    if all("cahk_s_index" in r for r in records):
        np.save(star_dir / "cahk_s_index.npy", np.array([r["cahk_s_index"] for r in records], dtype=np.float64))
        np.save(star_dir / "halpha_index.npy", np.array([r["halpha_index"] for r in records], dtype=np.float64))
    if all("cahk_snr" in r for r in records):
        np.save(star_dir / "cahk_snr.npy", np.array([r["cahk_snr"] for r in records], dtype=np.float64))

    meta = {
        "star_id": target.star_id,
        "instrument": instrument_name,
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "has_known_planet": target.has_known_planet,
        "expected_period_days": target.expected_period_days,
        "expected_k_m_s": target.expected_k_m_s,
        "notes": target.notes,
        "stellar_mass_msun": target.stellar_mass_msun,
        "num_epochs": len(records),
        "bjd_span_days": float(bjd[-1] - bjd[0]) if len(bjd) > 1 else 0.0,
        "snr_median": float(np.median(snr)),
        "has_drs_rv": bool(np.all(np.isfinite(drs_rv))),
    }
    (star_dir / "target_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download (multithreaded) & stage real ESO HARPS / ESPRESSO multi-order cohorts."
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/eso_harps_cohort_16o"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/eso_harps_fits_cache"))
    parser.add_argument("--targets-json", type=Path, default=None, help="Optional JSON list of custom targets.")
    parser.add_argument("--instruments", type=str, default="HARPS", help="Comma-separated default instruments (e.g. HARPS or HARPS,ESPRESSO).")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--min-spacing-days", type=float, default=0.45)
    parser.add_argument("--min-snr", type=float, default=40.0)
    parser.add_argument("--max-records", type=int, default=1500)
    parser.add_argument("--num-orders", type=int, default=16, help="Contiguous ln-lambda chunks across 4200-6012 A.")
    parser.add_argument("--num-pixels", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=12, help="Concurrent download threads.")
    parser.add_argument("--stage-workers", type=int, default=6, help="Concurrent FITS resampling threads.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip stars already staged in --out-dir.")
    parser.add_argument("--use-cache-only", action="store_true", help="Re-stage directly from cached FITS without TAP queries.")
    parser.add_argument("--dry-run", action="store_true", help="Only query ESO TAP counts without downloading.")
    args = parser.parse_args()

    default_insts = [s.strip().upper() for s in args.instruments.split(",") if s.strip()]
    if args.targets_json is not None:
        jobs = _load_targets_from_json(args.targets_json, default_insts)
    else:
        jobs = [(t, default_insts) for t in DEFAULT_MIXED_COHORT]

    # Flatten (target, instrument) pairs
    flat_jobs: list[tuple[CohortTarget, str]] = []
    for t, insts in jobs:
        for inst in insts:
            suffix = f"_{inst}" if len(insts) > 1 or args.targets_json is not None else ""
            t_inst = CohortTarget(
                star_id=f"{t.star_id}{suffix}",
                ra_deg=t.ra_deg,
                dec_deg=t.dec_deg,
                has_known_planet=t.has_known_planet,
                expected_period_days=t.expected_period_days,
                expected_k_m_s=t.expected_k_m_s,
                notes=t.notes,
                stellar_mass_msun=t.stellar_mass_msun,
            )
            flat_jobs.append((t_inst, inst))

    wave_min = 4200.0 if args.num_orders > 1 else 5000.0
    grid = LogLambdaGridSpec.from_instrument(
        HARPS, wave_min_angstrom=wave_min, wave_max_angstrom=6200.0, num_pixels=args.num_pixels
    )
    total_px = args.num_orders * args.num_pixels
    wave_end = float(grid.ln_lambda_min + total_px * grid.ln_lambda_step)
    print(
        f"PRISM-RV ESO Cohort Downloader ({len(flat_jobs)} jobs) | "
        f"O={args.num_orders} x L={args.num_pixels} ({total_px:,} px, {wave_min:.0f}-{math.exp(wave_end):.0f} A) | "
        f"dl_workers={args.workers}, stage_workers={args.stage_workers}",
        flush=True,
    )

    if args.dry_run:
        for t, inst in flat_jobs:
            cnt = count_eso_harps_spectra(t.ra_deg, t.dec_deg, min_snr=args.min_snr) if inst == "HARPS" else len(
                query_eso_harps_spectra(t.ra_deg, t.dec_deg, min_snr=args.min_snr, max_records=args.max_records, instrument_name=inst)
            )
            print(f"  {t.star_id:22s} | {inst:8s} | available S1D (SNR>={args.min_snr:.0f}): {cnt}", flush=True)
        return

    t_all = time.perf_counter()
    summaries: list[dict[str, Any]] = []
    for idx, (target, inst) in enumerate(flat_jobs, 1):
        t0 = time.perf_counter()
        staged_meta_p = args.out_dir / target.star_id / "target_meta.json"
        if args.skip_existing and staged_meta_p.exists() and (args.out_dir / target.star_id / "manifest.json").exists():
            meta = json.loads(staged_meta_p.read_text(encoding="utf-8"))
            summaries.append(meta)
            print(f"[{idx}/{len(flat_jobs)}] [cached] {target.star_id} (N={meta.get('num_epochs')})", flush=True)
            continue

        star_cache = args.cache_dir / target.star_id
        if args.use_cache_only:
            fits_paths = sorted(star_cache.glob("*.fits"))[: args.max_epochs]
            print(f"\n[{idx}/{len(flat_jobs)}] Staging {target.star_id} from {len(fits_paths)} cached FITS...", flush=True)
        else:
            print(f"\n[{idx}/{len(flat_jobs)}] Querying {target.star_id} ({inst})...", flush=True)
            rows = query_eso_harps_spectra(
                target.ra_deg,
                target.dec_deg,
                radius_deg=0.04,
                min_snr=args.min_snr,
                max_records=args.max_records,
                instrument_name=inst,
            )
            chosen = select_well_spaced_epochs(rows, max_epochs=args.max_epochs, min_spacing_days=args.min_spacing_days)
            if not chosen:
                print(f"  [skip] {target.star_id}: 0 spectra found", flush=True)
                continue
            print(f"  Found {len(rows)} spectra -> downloading {len(chosen)} epochs ({args.workers} threads)...", flush=True)

            fits_paths = []
            done = 0
            skipped = 0
            with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                futs = {
                    pool.submit(download_eso_dp_id, row["dp_id"], star_cache, access_url=row.get("access_url")): row["dp_id"]
                    for row in chosen
                }
                for fut in as_completed(futs):
                    try:
                        fits_paths.append(fut.result())
                    except Exception:
                        skipped += 1
                    done += 1
                    if done == 1 or done % 20 == 0 or done == len(chosen):
                        print(
                            f"    downloaded {len(fits_paths)}/{len(chosen)} (skipped {skipped}, {time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )

        if len(fits_paths) < 10:
            print(f"  [skip] {target.star_id}: only {len(fits_paths)} FITS available", flush=True)
            continue

        t_st = time.perf_counter()
        meta = stage_fits_parallel(
            target,
            fits_paths,
            args.out_dir,
            grid=grid,
            num_orders=args.num_orders,
            instrument_name=inst,
            stage_workers=max(1, int(args.stage_workers)),
        )
        summaries.append(meta)
        print(
            f"  Staged {target.star_id}: {meta['num_epochs']} epochs x {args.num_orders} orders "
            f"| span={meta['bjd_span_days']:.1f} d | med_SNR={meta['snr_median']:.1f} "
            f"(dl+stage={time.perf_counter() - t0:.1f}s, stage={time.perf_counter() - t_st:.1f}s)",
            flush=True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cohort_manifest.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"\nCohort staging complete ({len(summaries)}/{len(flat_jobs)}) in {time.perf_counter() - t_all:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
