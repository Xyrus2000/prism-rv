"""Zero-auth ESO Science Archive Phase 3 TAP client & HARPS S1D FITS ingestor.

Queries ``https://archive.eso.org/tap_obs/sync`` for public reduced HARPS
(R=115,000) 1D spectra (``ADP.*.fits``), downloads them with resumable caching,
parses standard ESO Phase 3 spectral binary tables (``WAVE``, ``FLUX``, ``ERR``)
plus official DRS headers (``BJD``, ``BERV``, ``AIRMASS``, ``SNR``, ``CCF RVC``),
and stages each star into verified ``float32``/``float64`` memmaps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

from astropy.io import fits
import numpy as np
import requests
from scipy.interpolate import CubicSpline

from prism_rv.contracts import DatasetContract, HARPS, LogLambdaGridSpec
from prism_rv.data.streaming import write_rv_memmap_split

from scipy.ndimage import percentile_filter


def estimate_smooth_continuum(
    flux: np.ndarray,
    *,
    window_px: int = 251,
    percentile: float = 95.0,
) -> np.ndarray:
    """Robust rolling upper-percentile continuum estimator for echelle S1D spectra."""
    arr = np.asarray(flux, dtype=np.float64)
    w = max(15, int(window_px) | 1)
    cont = percentile_filter(arr, percentile=percentile, size=w, mode="reflect")
    med = float(np.median(cont))
    floor = max(1e-6, 0.05 * abs(med)) if med > 0 else 1e-6
    return np.maximum(cont, floor)


ESO_TAP_SYNC_URL = "https://archive.eso.org/tap_obs/sync"
ESO_DATAPORTAL_FILE_URL = "https://dataportal.eso.org/dataportal_new/file/{dp_id}"


@dataclass(frozen=True)
class CohortTarget:
    """One star in a mixed exoplanet-host + quiet-null RV benchmark cohort."""

    star_id: str
    ra_deg: float
    dec_deg: float
    has_known_planet: bool
    expected_period_days: float | None = None
    expected_k_m_s: float | None = None
    notes: str = ""
    stellar_mass_msun: float = 1.0


DEFAULT_MIXED_COHORT: tuple[CohortTarget, ...] = (
    # Known exoplanet hosts (spanning Hot Jupiter -> multi-Neptune -> super-Earth)
    CohortTarget("51_Peg", 344.3666, 20.7688, True, 4.2308, 55.9, "Hot Jupiter (Mayor & Queloz 1995)", 1.11),
    CohortTarget("HD_10180", 24.4732, -60.5115, True, 5.7597, 4.53, "6-planet HARPS system (Lovis+2011)", 1.06),
    CohortTarget("HD_69830", 124.5998, -12.6322, True, 8.667, 3.51, "3-Neptune system (Lovis+2006)", 0.86),
    CohortTarget("HD_40307", 88.5177, -60.0235, True, 20.46, 4.55, "Multi-super-Earth (Mayor+2009)", 0.77),
    CohortTarget("HD_157172", 260.6319, -19.6156, True, 104.84, 5.20, "HARPS giant planet (Mayor+2011, blind-rediscovered!)", 0.95),
    # Known quiet / null RV-standard stars (no confirmed planets > 1.5 m/s)
    CohortTarget("HD_10700_TauCeti", 26.0170, -15.9375, False, None, None, "Quiet G8V RV standard (~1 m/s RMS)", 0.783),
    CohortTarget("HD_109200", 188.3806, -68.7558, False, None, None, "Quiet K1V HARPS RV standard", 0.82),
    CohortTarget("HD_20794", 49.9819, -43.0698, False, None, None, "Ultra-quiet G8V HARPS RV standard (100% unseen null)", 0.81),
)


def query_eso_harps_spectra(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_deg: float = 0.03,
    min_snr: float = 40.0,
    max_records: int = 200,
    timeout: float = 60.0,
    instrument_name: str = "HARPS",
) -> list[dict[str, Any]]:
    """Query ESO Phase 3 ObsCore TAP for public reduced HARPS or ESPRESSO 1D spectra."""
    inst = str(instrument_name).strip().upper()
    adql = (
        f"SELECT TOP {int(max_records)} target_name, dp_id, t_min, snr, access_url "
        "FROM ivoa.ObsCore "
        f"WHERE instrument_name='{inst}' "
        "AND dataproduct_type='spectrum' "
        f"AND snr >= {float(min_snr)} "
        f"AND CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {float(ra_deg)}, {float(dec_deg)}, {float(radius_deg)}))=1"
    )
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(
                ESO_TAP_SYNC_URL,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
                timeout=timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
            cols = [m["name"] for m in payload["metadata"]]
            rows = [dict(zip(cols, r)) for r in payload["data"]]
            rows.sort(key=lambda r: float(r["t_min"]))
            return rows
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def count_eso_harps_spectra(ra_deg: float, dec_deg: float, *, radius_deg: float = 0.03, min_snr: float = 40.0) -> int:
    adql = (
        "SELECT COUNT(*) FROM ivoa.ObsCore "
        "WHERE instrument_name='HARPS' AND dataproduct_type='spectrum' "
        f"AND snr >= {float(min_snr)} "
        f"AND CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {float(ra_deg)}, {float(dec_deg)}, {float(radius_deg)}))=1"
    )
    resp = requests.get(
        ESO_TAP_SYNC_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
        timeout=30.0,
    )
    resp.raise_for_status()
    return int(resp.json()["data"][0][0])


def select_well_spaced_epochs(
    rows: list[dict[str, Any]],
    *,
    max_epochs: int = 60,
    min_spacing_days: float = 0.35,
) -> list[dict[str, Any]]:
    """Subsample rows to avoid duplicate same-night burst exposures while preserving cadence."""
    if not rows:
        return []
    deduped: list[dict[str, Any]] = []
    last_t = -1e18
    for r in rows:
        t = float(r["t_min"])
        if t - last_t >= min_spacing_days:
            deduped.append(r)
            last_t = t
    if len(deduped) <= max_epochs:
        return deduped
    idx = np.linspace(0, len(deduped) - 1, max_epochs, dtype=int)
    return [deduped[int(i)] for i in idx]


def download_eso_dp_id(
    dp_id: str,
    dest_dir: Path | str,
    *,
    access_url: str | None = None,
    timeout: float = 60.0,
) -> Path:
    """Download one ESO Phase 3 HARPS FITS file directly from ESO DataPortal (resumable)."""
    del access_url  # ObsCore access_url is a DataLink VOTable; use direct DataPortal FITS endpoint
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_id = dp_id.replace(":", "_").replace("/", "_")
    out_path = out_dir / f"{safe_id}.fits"
    if out_path.exists() and out_path.stat().st_size > 20_000:
        with out_path.open("rb") as fh:
            if fh.read(6) == b"SIMPLE":
                return out_path
    url = ESO_DATAPORTAL_FILE_URL.format(dp_id=dp_id)
    tmp_path = out_dir / f"{safe_id}.fits.part"
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            fh.write(chunk)
            with tmp_path.open("rb") as fh:
                magic = fh.read(6)
            if magic != b"SIMPLE":
                tmp_path.unlink(missing_ok=True)
                raise RuntimeError(f"downloaded non-FITS payload for {dp_id} from {url} (magic={magic!r})")
            tmp_path.replace(out_path)
            return out_path
        except requests.HTTPError as exc:
            tmp_path.unlink(missing_ok=True)
            if exc.response is not None and exc.response.status_code in (401, 403, 404):
                raise
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
            time.sleep(2.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _header_float(hdr: Any, keys: tuple[str, ...], default: float) -> float:
    for k in keys:
        if k in hdr and hdr[k] is not None:
            try:
                v = float(hdr[k])
                if np.isfinite(v):
                    return v
            except (TypeError, ValueError):
                continue
    return float(default)


def _compute_cahk_snr(
    wave: np.ndarray,
    raw_flux: np.ndarray,
    raw_err: np.ndarray | None,
    drs_rv_km_s: float,
    hdr0: Any | None = None,
) -> float:
    """Estimate blue-order Ca II H&K continuum SNR around ``3900-4000 A``.

    Priority:
      1. Direct ``median(flux / err)`` in the Mount Wilson V/R continuum bands
         (exact when the FITS table provides finite positive ``ERR``, e.g. ESPRESSO).
      2. Official blue-order DRS header keywords (``ESO DRS SPE EXT SN4/5/6`` or
         ``ESO QC ORDER5 SNR`` on HARPS / HARPS-N).
      3. Photon-noise fallback ``sqrt(median(flux))`` in the V/R continuum bands.
    """
    v_shift_km_s = drs_rv_km_s if np.isfinite(drs_rv_km_s) else 0.0
    w_rest = wave / (1.0 + v_shift_km_s / 299_792.458)
    m_vr = ((np.abs(w_rest - 3901.07) <= 10.0) | (np.abs(w_rest - 4001.07) <= 10.0)) & np.isfinite(raw_flux) & (raw_flux > 0.0)
    if raw_err is not None:
        m_err = m_vr & np.isfinite(raw_err) & (raw_err > 0.0)
        if int(np.sum(m_err)) >= 10:
            val = float(np.nanmedian(raw_flux[m_err] / raw_err[m_err]))
            if np.isfinite(val) and val > 0.0:
                return val
    if hdr0 is not None:
        hdr_vals = []
        for k in (
            "HIERARCH ESO DRS SPE EXT SN4",
            "HIERARCH ESO DRS SPE EXT SN5",
            "HIERARCH ESO DRS SPE EXT SN6",
            "HIERARCH ESO QC ORDER5 SNR",
            "HIERARCH ESO QC ORDER6 SNR",
        ):
            if k in hdr0 and hdr0[k] is not None:
                try:
                    v = float(hdr0[k])
                    if np.isfinite(v) and v > 0.0:
                        hdr_vals.append(v)
                except (TypeError, ValueError):
                    continue
        if hdr_vals:
            return float(np.median(hdr_vals))
    if int(np.sum(m_vr)) >= 10:
        med_f = float(np.nanmedian(raw_flux[m_vr]))
        if np.isfinite(med_f) and med_f > 0.0:
            return float(np.sqrt(med_f))
    return float("nan")


def _compute_activity_indices(
    wave: np.ndarray, raw_flux: np.ndarray, drs_rv_km_s: float
) -> tuple[float, float]:
    """Compute rest-frame Mount Wilson Ca II H&K S-index and H-alpha index."""
    v_shift_km_s = drs_rv_km_s if np.isfinite(drs_rv_km_s) else 0.0
    w_rest = wave / (1.0 + v_shift_km_s / 299_792.458)

    def _band_med(center_a: float, half_w: float) -> float:
        m = (np.abs(w_rest - center_a) <= half_w) & np.isfinite(raw_flux)
        return float(np.nanmedian(raw_flux[m])) if int(np.sum(m)) >= 3 else float("nan")

    fk, fh = _band_med(3933.66, 0.55), _band_med(3968.47, 0.55)
    fv, fr = _band_med(3901.07, 10.0), _band_med(4001.07, 10.0)
    cahk_s = (
        (fk + fh) / max(fv + fr, 1e-12)
        if np.all(np.isfinite([fk, fh, fv, fr])) and (fv + fr) > 0
        else float("nan")
    )
    hac, hal, har = _band_med(6562.81, 0.35), _band_med(6550.0, 5.0), _band_med(6575.0, 5.0)
    halpha_idx = (
        hac / max(0.5 * (hal + har), 1e-12)
        if np.all(np.isfinite([hac, hal, har])) and (hal + har) > 0
        else float("nan")
    )
    return cahk_s, halpha_idx


def load_eso_harps_adp_fits(
    fits_path: Path | str,
    grid: LogLambdaGridSpec,
) -> dict[str, Any]:
    """Parse one ESO Phase 3 HARPS ``ADP.*.fits`` spectrum onto ``grid`` in ``float64``."""
    path = Path(fits_path)
    with fits.open(path) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header if len(hdul) > 1 else hdr0
        tbl = hdul[1].data
        names = {n.upper(): n for n in (tbl.names or [])}
        w_col = names.get("WAVE") or names.get("WAVELENGTH") or names.get("WAVELENGTH_AIR")
        f_col = names.get("FLUX")
        e_col = names.get("ERR") or names.get("FLUX_ERR") or names.get("ERROR")
        if w_col is None or f_col is None:
            raise ValueError(f"unrecognized ESO HARPS table columns in {path}: {tbl.names}")

        wave = np.asarray(tbl[w_col], dtype=np.float64).reshape(-1)
        raw_flux = np.asarray(tbl[f_col], dtype=np.float64).reshape(-1)
        raw_err = (
            np.asarray(tbl[e_col], dtype=np.float64).reshape(-1)
            if e_col is not None
            else np.sqrt(np.maximum(raw_flux, 1.0))
        )

    # ESO HARPS ADP WAVE can be in Angstroms (>1000) or nm (<1000); normalize to Angstroms
    if float(np.nanmedian(wave)) < 1500.0:
        wave = wave * 10.0

    bjd = _header_float(
        hdr0,
        ("HIERARCH ESO DRS BJD", "MJD-OBS", "BJD"),
        default=_header_float(hdr1, ("HIERARCH ESO DRS BJD", "MJD-OBS"), default=2455000.0),
    )
    if bjd < 2_400_000.0:
        bjd += 2_400_000.5
    berv = _header_float(
        hdr0,
        ("HIERARCH ESO DRS BERV", "BERV"),
        default=_header_float(hdr1, ("HIERARCH ESO DRS BERV",), default=0.0),
    )
    airmass = _header_float(
        hdr0,
        ("HIERARCH ESO TEL AIRM START", "AIRMASS"),
        default=1.2,
    )
    snr = _header_float(
        hdr0,
        ("SNR", "HIERARCH ESO DRS SPE EXT SN45"),
        default=_header_float(hdr1, ("SNR",), default=120.0),
    )
    drs_rv_km_s = _header_float(
        hdr0,
        ("HIERARCH ESO DRS CCF RVC", "HIERARCH ESO DRS CCF RV"),
        default=float("nan"),
    )
    # Official HARPS DRS CCF RV (km/s -> m/s) stored for ground-truth cross-check ONLY
    drs_rv_km_s = _header_float(
        hdr0,
        ("HIERARCH ESO DRS CCF RVC", "HIERARCH ESO DRS CCF RV"),
        default=float("nan"),
    )
    drs_rv_m_s = drs_rv_km_s * 1e3 if np.isfinite(drs_rv_km_s) else float("nan")
    cahk_s, halpha_idx = _compute_activity_indices(wave, raw_flux, drs_rv_km_s)
    cahk_snr = _compute_cahk_snr(wave, raw_flux, raw_err if e_col is not None else None, drs_rv_km_s, hdr0=hdr0)

    valid = np.isfinite(wave) & np.isfinite(raw_flux) & (wave > 0.0) & (raw_flux > -1e6)
    wave_v = wave[valid]
    flux_v = raw_flux[valid]
    err_v = np.where(
        np.isfinite(raw_err[valid]) & (raw_err[valid] > 0.0),
        raw_err[valid],
        np.sqrt(np.maximum(np.abs(flux_v), 1e-30)),
    )
    # Normalize arbitrary physical flux units (e.g. ESPRESSO cgs ~1e-11 erg/s/cm^2/A) to O(1)
    pos_f = flux_v[flux_v > 0.0]
    if pos_f.size > 0:
        f_scale = float(np.nanmedian(pos_f))
        if np.isfinite(f_scale) and f_scale > 0.0:
            flux_v = flux_v / f_scale
            err_v = err_v / f_scale

    order = np.argsort(wave_v)
    src_ln = np.log(wave_v[order])
    flux_v = flux_v[order]
    err_v = err_v[order]
    # Remove duplicate wavelengths if any
    uniq_mask = np.concatenate([[True], np.diff(src_ln) > 1e-12])
    src_ln = src_ln[uniq_mask]
    flux_v = flux_v[uniq_mask]
    err_v = err_v[uniq_mask]

    target_ln = grid.ln_lambda_grid()
    cs = CubicSpline(src_ln, flux_v, extrapolate=False)
    resamp_flux = cs(target_ln)
    resamp_err = np.interp(target_ln, src_ln, err_v)

    dq = np.isfinite(resamp_flux) & np.isfinite(resamp_err) & (resamp_err > 0.0) & (resamp_flux > 0.0)
    med_f = float(np.nanmedian(resamp_flux[dq])) if np.any(dq) else 1.0
    resamp_flux = np.where(dq, resamp_flux, med_f)
    resamp_err = np.where(dq, resamp_err, max(abs(med_f) * 0.05, 1e-3))

    cont = estimate_smooth_continuum(resamp_flux, window_px=251, percentile=95.0)
    norm_flux = np.clip(resamp_flux / cont, 0.01, 2.5).astype(np.float32)
    norm_sigma = np.clip(resamp_err / cont, 1e-4, 0.5).astype(np.float32)

    return {
        "flux_obs": norm_flux[None, :],
        "sigma_flux": norm_sigma[None, :],
        "dq_mask": dq.astype(np.float32)[None, :],
        "bjd": bjd,
        "berv_km_s": berv,
        "lsf_fwhm_km_s": HARPS.default_lsf_fwhm_km_s,
        "airmass": airmass,
        "order_snr": snr,
        "drs_rv_m_s": drs_rv_m_s,
        "cahk_s_index": cahk_s,
        "cahk_snr": cahk_snr,
        "halpha_index": halpha_idx,
    }


def load_eso_harps_adp_fits_multiorder(
    fits_path: Path | str,
    base_grid: LogLambdaGridSpec,
    *,
    num_orders: int = 16,
) -> dict[str, Any]:
    """Parse one ESO Phase 3 HARPS ``ADP.*.fits`` into ``[num_orders, L]`` contiguous ``ln lambda`` chunks.

    Each order ``o`` has length ``base_grid.num_pixels`` and identical velocity
    step ``base_grid.ln_lambda_step``, so vectorized 1D Fourier Doppler shifts
    operate simultaneously across all ``num_orders`` orders on GPU.
    """
    path = Path(fits_path)
    with fits.open(path) as hdul:
        hdr0 = hdul[0].header
        hdr1 = hdul[1].header if len(hdul) > 1 else hdr0
        tbl = hdul[1].data
        names = {n.upper(): n for n in (tbl.names or [])}
        w_col = names.get("WAVE") or names.get("WAVELENGTH") or names.get("WAVELENGTH_AIR")
        f_col = names.get("FLUX")
        e_col = names.get("ERR") or names.get("FLUX_ERR") or names.get("ERROR")
        if w_col is None or f_col is None:
            raise ValueError(f"unrecognized ESO HARPS table columns in {path}: {tbl.names}")

        wave = np.asarray(tbl[w_col], dtype=np.float64).reshape(-1)
        raw_flux = np.asarray(tbl[f_col], dtype=np.float64).reshape(-1)
        raw_err = (
            np.asarray(tbl[e_col], dtype=np.float64).reshape(-1)
            if e_col is not None
            else np.sqrt(np.maximum(raw_flux, 1.0))
        )

    if float(np.nanmedian(wave)) < 1500.0:
        wave = wave * 10.0

    bjd = _header_float(
        hdr0,
        ("HIERARCH ESO DRS BJD", "HIERARCH ESO QC BJD", "MJD-OBS", "BJD"),
        default=_header_float(hdr1, ("HIERARCH ESO DRS BJD", "HIERARCH ESO QC BJD", "MJD-OBS"), default=2455000.0),
    )
    if bjd < 2_400_000.0:
        bjd += 2_400_000.5
    berv = _header_float(
        hdr0,
        ("HIERARCH ESO DRS BERV", "HIERARCH ESO QC BERV", "BERV"),
        default=_header_float(hdr1, ("HIERARCH ESO DRS BERV", "HIERARCH ESO QC BERV"), default=0.0),
    )
    airmass = _header_float(
        hdr0,
        (
            "HIERARCH ESO TEL AIRM START",
            "HIERARCH ESO TEL1 AIRM START",
            "HIERARCH ESO TEL2 AIRM START",
            "HIERARCH ESO TEL3 AIRM START",
            "HIERARCH ESO TEL4 AIRM START",
            "AIRMASS",
        ),
        default=1.2,
    )
    snr = _header_float(
        hdr0,
        ("SNR", "HIERARCH ESO DRS SPE EXT SN45", "HIERARCH ESO QC ORDER45 SNR"),
        default=_header_float(hdr1, ("SNR",), default=120.0),
    )
    drs_rv_km_s = _header_float(
        hdr0,
        ("HIERARCH ESO DRS CCF RVC", "HIERARCH ESO DRS CCF RV", "HIERARCH ESO QC CCF RV"),
        default=float("nan"),
    )
    drs_rv_m_s = drs_rv_km_s * 1e3 if np.isfinite(drs_rv_km_s) else float("nan")
    cahk_s, halpha_idx = _compute_activity_indices(wave, raw_flux, drs_rv_km_s)
    cahk_snr = _compute_cahk_snr(wave, raw_flux, raw_err if e_col is not None else None, drs_rv_km_s, hdr0=hdr0)

    valid = np.isfinite(wave) & np.isfinite(raw_flux) & (wave > 0.0) & (raw_flux > -1e6)
    wave_v = wave[valid]
    flux_v = raw_flux[valid]
    err_v = np.where(
        np.isfinite(raw_err[valid]) & (raw_err[valid] > 0.0),
        raw_err[valid],
        np.sqrt(np.maximum(np.abs(flux_v), 1e-30)),
    )
    # Normalize arbitrary physical flux units (e.g. ESPRESSO cgs ~1e-11 erg/s/cm^2/A) to O(1)
    pos_f = flux_v[flux_v > 0.0]
    if pos_f.size > 0:
        f_scale = float(np.nanmedian(pos_f))
        if np.isfinite(f_scale) and f_scale > 0.0:
            flux_v = flux_v / f_scale
            err_v = err_v / f_scale

    order = np.argsort(wave_v)
    src_ln = np.log(wave_v[order])
    flux_v = flux_v[order]
    err_v = err_v[order]
    uniq_mask = np.concatenate([[True], np.diff(src_ln) > 1e-12])
    src_ln = src_ln[uniq_mask]
    flux_v = flux_v[uniq_mask]
    err_v = err_v[uniq_mask]

    total_px = int(num_orders) * int(base_grid.num_pixels)
    full_ln = base_grid.ln_lambda_min + np.arange(total_px, dtype=np.float64) * base_grid.ln_lambda_step
    cs = CubicSpline(src_ln, flux_v, extrapolate=False)
    resamp_flux = cs(full_ln)
    resamp_err = np.interp(full_ln, src_ln, err_v)

    dq = np.isfinite(resamp_flux) & np.isfinite(resamp_err) & (resamp_err > 0.0) & (resamp_flux > 0.0)
    med_f = float(np.nanmedian(resamp_flux[dq])) if np.any(dq) else 1.0
    resamp_flux = np.where(dq, resamp_flux, med_f)
    resamp_err = np.where(dq, resamp_err, max(abs(med_f) * 0.05, 1e-3))

    flux_orders = np.empty((num_orders, base_grid.num_pixels), dtype=np.float32)
    sig_orders = np.empty((num_orders, base_grid.num_pixels), dtype=np.float32)
    dq_orders = dq.reshape(num_orders, base_grid.num_pixels).astype(np.float32)
    for o in range(num_orders):
        lo = o * base_grid.num_pixels
        hi = lo + base_grid.num_pixels
        dq_o = dq[lo:hi]
        if float(np.mean(dq_o)) < 0.98:
            # Drop HARPS red/blue CCD chip-gap orders (e.g. 5304-5337 A) cleanly to prevent FFT cliffs
            flux_orders[o] = 1.0
            sig_orders[o] = 1.0
            dq_orders[o] = 0.0
            continue
        f_o = resamp_flux[lo:hi]
        e_o = resamp_err[lo:hi]
        cont_o = estimate_smooth_continuum(f_o, window_px=251, percentile=95.0)
        flux_orders[o] = np.clip(f_o / cont_o, 0.01, 2.5).astype(np.float32)
        raw_sig_o = e_o / cont_o
        sig_floor = max(1e-4, 0.25 * float(np.median(raw_sig_o)))
        sig_orders[o] = np.clip(raw_sig_o, sig_floor, 0.5).astype(np.float32)

    return {
        "flux_obs": flux_orders,
        "sigma_flux": sig_orders,
        "dq_mask": dq_orders,
        "bjd": bjd,
        "berv_km_s": berv,
        "lsf_fwhm_km_s": HARPS.default_lsf_fwhm_km_s,
        "airmass": airmass,
        "order_snr": snr,
        "drs_rv_m_s": drs_rv_m_s,
        "cahk_s_index": cahk_s,
        "cahk_snr": cahk_snr,
        "halpha_index": halpha_idx,
    }


def stage_eso_harps_star(
    target: CohortTarget,
    fits_files: list[Path],
    out_dir: Path | str,
    *,
    grid: LogLambdaGridSpec | None = None,
    num_orders: int = 16,
) -> dict[str, Any]:
    """Stage one real ESO HARPS star's FITS files into a verified multi-order memmap directory."""
    if grid is None:
        if num_orders > 1:
            grid = LogLambdaGridSpec.from_instrument(
                HARPS, wave_min_angstrom=4200.0, wave_max_angstrom=6100.0, num_pixels=8192
            )
        else:
            grid = LogLambdaGridSpec.from_instrument(
                HARPS, wave_min_angstrom=5000.0, wave_max_angstrom=5260.0, num_pixels=8192
            )
    if num_orders > 1:
        records = [load_eso_harps_adp_fits_multiorder(f, grid, num_orders=num_orders) for f in fits_files]
    else:
        records = [load_eso_harps_adp_fits(f, grid) for f in fits_files]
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
        instrument_name=HARPS.name,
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
        **asdict(target),
        "num_epochs": len(records),
        "bjd_span_days": float(bjd[-1] - bjd[0]) if len(bjd) > 1 else 0.0,
        "snr_median": float(np.median(snr)),
        "has_drs_rv": bool(np.all(np.isfinite(drs_rv))),
    }
    (star_dir / "target_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
