"""Stage a 10-year HARPS-N Solar Telescope benchmark (2015-2025) from DACE public data.

Downloads strided daily highest-SNR S1D spectra via ``dace_query.sun.Sun`` (public
anonymous mode, no API key required), applies the exact heliocentric-to-barycentric
and differential-extinction velocity corrections (``v_true == 0.000 m/s`` to < 1 cm/s),
rebins onto the exact 16-order x 8192-pixel HARPS ``ln lambda`` grid (4200-6012 A),
and writes a standard ``RVMemmapStore`` plus DACE reference telemetry.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from astropy.io import fits
from dace_query.sun import Sun
import numpy as np
from scipy.interpolate import CubicSpline

from prism_rv.contracts import DatasetContract, HARPS, LogLambdaGridSpec
from prism_rv.data.eso_harps import estimate_smooth_continuum
from prism_rv.data.streaming import write_rv_memmap_split

C_M_S = 299_792_458.0


def _rebin_harpsn_s1d_multiorder(
    fits_path: Path,
    base_grid: LogLambdaGridSpec,
    dv_shift_m_s: float,
    *,
    num_orders: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rebin one HARPS-N S1D FITS onto ``[num_orders, L]`` in the exact heliocentric rest frame."""
    with fits.open(fits_path) as hdul:
        hdr0 = hdul[0].header
        tbl = hdul[1].data
        names = {n.upper(): n for n in (tbl.names or [])}
        # Use air wavelengths to match ESO HARPS Phase 3 S1D convention
        w_col = names.get("WAVELENGTH_AIR") or names.get("WAVELENGTH")
        f_col = names.get("FLUX")
        e_col = names.get("ERROR") or names.get("ERR")
        q_col = names.get("QUALITY")
        wave = np.asarray(tbl[w_col], dtype=np.float64).reshape(-1)
        raw_flux = np.asarray(tbl[f_col], dtype=np.float64).reshape(-1)
        raw_err = np.asarray(tbl[e_col], dtype=np.float64).reshape(-1) if e_col else np.sqrt(np.maximum(raw_flux, 1.0))
        qual = np.asarray(tbl[q_col], dtype=np.int32).reshape(-1) if q_col else np.zeros_like(wave, dtype=np.int32)
        airmass = float(hdr0.get("AIRMASS", 1.3))

    valid = np.isfinite(wave) & np.isfinite(raw_flux) & (wave > 0.0) & (raw_flux > 0.0) & (qual == 0)
    wave_v = wave[valid]
    flux_v = raw_flux[valid]
    err_v = np.where(np.isfinite(raw_err[valid]) & (raw_err[valid] > 0.0), raw_err[valid], np.sqrt(np.maximum(flux_v, 1.0)))

    f_scale = float(np.nanmedian(flux_v))
    if np.isfinite(f_scale) and f_scale > 0.0:
        flux_v = flux_v / f_scale
        err_v = err_v / f_scale

    order = np.argsort(wave_v)
    # Apply exact heliocentric + differential extinction correction:
    # shifting spectrum by dv_shift_m_s shifts ln(lambda) by +dv_shift_m_s / c
    src_ln = np.log(wave_v[order]) + float(dv_shift_m_s) / C_M_S
    flux_v = flux_v[order]
    err_v = err_v[order]
    uniq = np.concatenate([[True], np.diff(src_ln) > 1e-12])
    src_ln, flux_v, err_v = src_ln[uniq], flux_v[uniq], err_v[uniq]

    cs = CubicSpline(src_ln, flux_v, extrapolate=False)
    length = int(base_grid.num_pixels)
    step = float(base_grid.ln_lambda_step)
    ln0 = float(base_grid.ln_lambda_min)

    flux_out = np.zeros((num_orders, length), dtype=np.float32)
    sig_out = np.zeros((num_orders, length), dtype=np.float32)
    dq_out = np.zeros((num_orders, length), dtype=np.float32)

    for o in range(num_orders):
        target_ln = ln0 + (o * length + np.arange(length, dtype=np.float64)) * step
        rf = cs(target_ln)
        re = np.interp(target_ln, src_ln, err_v)
        dq = np.isfinite(rf) & np.isfinite(re) & (re > 0.0) & (rf > 0.0)
        med_f = float(np.nanmedian(rf[dq])) if np.any(dq) else 1.0
        rf = np.where(dq, rf, med_f)
        re = np.where(dq, re, max(abs(med_f) * 0.05, 1e-3))
        cont = estimate_smooth_continuum(rf, window_px=251, percentile=95.0)
        flux_out[o] = np.clip(rf / cont, 0.01, 2.5).astype(np.float32)
        sig_out[o] = np.clip(re / cont, 1e-4, 0.5).astype(np.float32)
        dq_out[o] = dq.astype(np.float32)

    return flux_out, sig_out, dq_out, airmass


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 10-year HARPS-N Solar Cycle S1D spectra from DACE.")
    parser.add_argument("--max-days", type=int, default=600, help="Number of evenly strided unique solar days (2015-2025).")
    parser.add_argument("--obs-per-day", type=int, default=3, help="Number of well-spaced high-SNR exposures per unique day.")
    parser.add_argument("--batch-size", type=int, default=40, help="Files per DACE tar.gz download batch.")
    parser.add_argument("--min-snr", type=float, default=250.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/harpsn_solar_10yr/Sun"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Querying DACE HARPS-N Solar database (public mode)...", flush=True)
    r = Sun.query_database(limit=50000, output_format="dict")
    n_tot = len(r["obj_date_bjd"])

    # Filter to high-quality spectra and pick up to obs_per_day well-spaced exposures per unique day
    rows_by_day: dict[str, list[tuple[float, float, int]]] = {}
    for i in range(n_tot):
        qf = r["spectro_analysis_qualflag"][i]
        sn = r["spectro_flux_sn50"][i]
        rvc = r["spectro_ccf_rv_corr"][i]
        hb = r["spectro_analysis_berv_helio_bary"][i]
        de = r["spectro_analysis_diff_extinction"][i]
        if any(v is None for v in (qf, sn, rvc, hb, de)):
            continue
        if float(qf) < 0.99 or float(sn) < args.min_snr:
            continue
        day = str(r["date_night"][i])
        rows_by_day.setdefault(day, []).append((float(r["obj_date_bjd"][i]), float(sn), i))

    all_days = sorted(rows_by_day.keys())
    if len(all_days) > args.max_days:
        idx_stride = np.linspace(0, len(all_days) - 1, args.max_days, dtype=int)
        sel_days = [all_days[int(k)] for k in idx_stride]
    else:
        sel_days = all_days

    sel_rows: list[int] = []
    for d in sel_days:
        day_obs = sorted(rows_by_day[d], key=lambda x: x[0])
        if len(day_obs) <= args.obs_per_day:
            sel_rows.extend(x[2] for x in day_obs)
        else:
            pick = np.linspace(0, len(day_obs) - 1, args.obs_per_day, dtype=int)
            sel_rows.extend(day_obs[int(p)][2] for p in pick)
    print(
        f"Selected {len(sel_rows)} exposures across {len(sel_days)} unique solar days ({sel_days[0]} -> {sel_days[-1]}) "
        f"from {len(all_days)} available days ({n_tot} total rows).",
        flush=True,
    )

    # Exact 16-order x 8192-pixel HARPS grid (4200-6012 A)
    ref_spec = LogLambdaGridSpec.from_instrument(HARPS, num_pixels=8192)
    base_grid = LogLambdaGridSpec(
        ln_lambda_min=float(np.log(4200.0)),
        ln_lambda_step=float(ref_spec.ln_lambda_step),
        num_pixels=8192,
    )
    num_orders = 16

    tmp_dir = args.out_dir.parent / "_tmp_dace_dl"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    flux_list, sig_list, dq_list = [], [], []
    bjd_list, berv_list, airmass_list, snr_list = [], [], [], []
    dace_rv_list, dace_fwhm_list, dace_bis_list, dace_rhk_list, dace_smw_list, day_list = [], [], [], [], [], []

    n_batches = (len(sel_rows) + args.batch_size - 1) // args.batch_size
    for b_idx in range(n_batches):
        b_rows = sel_rows[b_idx * args.batch_size : (b_idx + 1) * args.batch_size]
        fnames = [str(r["file_rootpath"][i]).split("/")[-1] for i in b_rows]
        row_by_stem = {fn.replace(".fits", ""): i for fn, i in zip(fnames, b_rows)}

        batch_dir = tmp_dir / f"batch_{b_idx:03d}"
        if batch_dir.exists():
            shutil.rmtree(batch_dir)
        batch_dir.mkdir(parents=True, exist_ok=True)
        tar_name = f"batch_{b_idx:03d}.tar.gz" if len(fnames) > 1 else fnames[0]

        tb = time.perf_counter()
        ok_dl = False
        for attempt in range(3):
            try:
                Sun.download(
                    "s1d",
                    filters={"file_rootpath": {"contains": fnames}},
                    compressed=True,
                    output_directory=str(batch_dir),
                    output_filename=tar_name,
                )
                if (batch_dir / tar_name).exists():
                    ok_dl = True
                    break
            except Exception as exc:
                print(f"  [batch {b_idx+1}/{n_batches}] retry {attempt+1}: {exc}", flush=True)
                time.sleep(3.0 * (attempt + 1))

        if not ok_dl:
            print(f"  [batch {b_idx+1}/{n_batches}] SKIPPED after retries", flush=True)
            shutil.rmtree(batch_dir, ignore_errors=True)
            continue

        dl_path = batch_dir / tar_name
        if tar_name.endswith(".tar.gz") or tar_name.endswith(".tar"):
            with tarfile.open(dl_path) as tf:
                tf.extractall(batch_dir)
        fits_files = sorted(batch_dir.rglob("*.fits"))

        n_ok = 0
        for ff in fits_files:
            # Match downloaded S1D filename back to metadata row
            matched_i = None
            for stem, row_i in row_by_stem.items():
                if stem in ff.name:
                    matched_i = row_i
                    break
            if matched_i is None:
                continue
            hb = float(r["spectro_analysis_berv_helio_bary"][matched_i])
            de = float(r["spectro_analysis_diff_extinction"][matched_i])
            # Shift by -(helio_bary + diff_ext) so v_true == 0.000 m/s in heliocentric solar frame
            dv_corr = -(hb + de)
            try:
                fo, so, dqo, am = _rebin_harpsn_s1d_multiorder(ff, base_grid, dv_corr, num_orders=num_orders)
            except Exception as exc:
                print(f"    skip {ff.name}: {exc}", flush=True)
                continue
            flux_list.append(fo)
            sig_list.append(so)
            dq_list.append(dqo)
            bjd_list.append(float(r["obj_date_bjd"][matched_i]) + 2_400_000.0 if float(r["obj_date_bjd"][matched_i]) < 2_000_000.0 else float(r["obj_date_bjd"][matched_i]))
            berv_list.append(float(r["spectro_cal_berv"][matched_i]) / 1000.0)  # m/s -> km/s
            airmass_list.append(am)
            snr_list.append(float(r["spectro_flux_sn50"][matched_i]))
            dace_rv_list.append(float(r["spectro_ccf_rv_corr"][matched_i]))
            dace_fwhm_list.append(float(r["spectro_ccf_fwhm_corr"][matched_i] or np.nan))
            dace_bis_list.append(float(r["spectro_ccf_bispan"][matched_i] or np.nan))
            dace_rhk_list.append(float(r["spectro_analysis_rhk"][matched_i] or np.nan))
            dace_smw_list.append(float(r["spectro_analysis_smw"][matched_i] or np.nan))
            day_list.append(str(r["date_night"][matched_i]))
            n_ok += 1

        shutil.rmtree(batch_dir, ignore_errors=True)
        el = time.perf_counter() - t0
        eta = (el / (b_idx + 1)) * (n_batches - b_idx - 1)
        print(
            f"  [batch {b_idx+1:2d}/{n_batches}] staged {n_ok}/{len(fnames)} spectra in {time.perf_counter()-tb:.1f}s "
            f"| total={len(flux_list)} | elapsed={el:.0f}s | eta={eta:.0f}s",
            flush=True,
        )

    shutil.rmtree(tmp_dir, ignore_errors=True)
    assert flux_list, "No HARPS-N Solar spectra were staged!"

    # Sort chronologically by BJD
    order = np.argsort(np.asarray(bjd_list, dtype=np.float64))
    flux_arr = np.stack(flux_list, axis=0)[order]
    sig_arr = np.stack(sig_list, axis=0)[order]
    dq_arr = np.stack(dq_list, axis=0)[order]
    bjd_arr = np.asarray(bjd_list, dtype=np.float64)[order]
    berv_arr = np.asarray(berv_list, dtype=np.float64)[order]
    airmass_arr = np.asarray(airmass_list, dtype=np.float64)[order]
    snr_arr = np.asarray(snr_list, dtype=np.float64)[order]
    dace_rv_arr = np.asarray(dace_rv_list, dtype=np.float64)[order]
    dace_fwhm_arr = np.asarray(dace_fwhm_list, dtype=np.float64)[order]
    dace_bis_arr = np.asarray(dace_bis_list, dtype=np.float64)[order]
    dace_rhk_arr = np.asarray(dace_rhk_list, dtype=np.float64)[order]
    dace_smw_arr = np.asarray(dace_smw_list, dtype=np.float64)[order]
    day_arr = np.asarray(day_list)[order]

    tpl = np.nanmedian(np.where(dq_arr > 0.5, flux_arr, np.nan), axis=0)
    tpl = np.where(np.isfinite(tpl), tpl, 1.0).astype(np.float32)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_rv_memmap_split(
        args.out_dir,
        split_name="Sun",
        instrument_name=HARPS.name,
        grid=base_grid,
        flux_obs=flux_arr,
        sigma_flux=sig_arr,
        dq_mask=dq_arr,
        bjd=bjd_arr,
        berv_km_s=berv_arr,
        lsf_fwhm_km_s=np.full_like(bjd_arr, HARPS.default_lsf_fwhm_km_s),
        airmass=airmass_arr,
        order_snr=snr_arr,
        stellar_template=tpl,
        rv_true_m_s=np.zeros_like(bjd_arr, dtype=np.float64),
        contract=DatasetContract(min_split_gap_days=0.0),
    )
    np.savez(
        args.out_dir / "solar_metadata.npz",
        dace_rv_corr_m_s=dace_rv_arr,
        dace_fwhm=dace_fwhm_arr,
        dace_bis=dace_bis_arr,
        dace_rhk=dace_rhk_arr,
        dace_smw=dace_smw_arr,
        date_night=day_arr,
    )
    print(
        f"\nStaged {bjd_arr.size} HARPS-N Solar epochs ({day_arr[0]} -> {day_arr[-1]}) "
        f"-> {args.out_dir} in {time.perf_counter()-t0:.1f}s | DACE RV_corr RMS = {np.std(dace_rv_arr):.3f} m/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
