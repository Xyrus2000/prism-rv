"""Open-archive blind exoplanet hunt on unconfirmed ESO HARPS stars.

Workflow:
  1. ``--discover-targets``: Queries ESO Phase 3 TAP for bright HD stars with
     90-220 high-SNR (>=60) multi-year HARPS spectra, cross-matches against the
     live NASA Exoplanet Archive TAP to exclude all known planet hosts, and
     writes ``configs/blind_hunt_targets.json``.
  2. Default hunt run: Downloads up to ``--max-epochs`` well-spaced real HARPS
     spectra per star (multithreaded ``--workers 8``), stages 16 orders
     (4200-6012 A), runs zero-shot ``checkpoints/prism_rv_v95_cahk.pt`` + ``SERVAL`` +
     strict vetting (FAP < 1e-4, annual/BERV alias rejection, CCF FWHM/BIS
     activity-correlation rejection), and outputs ranked candidates with
     exact ``M_p sin(i)`` and ``a [AU]``.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import torch

from prism_rv.astro_methods import compute_ccf_and_indicators
from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.contracts import HARPS, LogLambdaGridSpec
from prism_rv.data.carmenes import (
    download_carmenes_fits,
    query_carmenes_objects,
    query_carmenes_spectra,
    select_well_spaced_carmenes,
    stage_carmenes_star,
)
from prism_rv.data.eso_harps import (
    CohortTarget,
    ESO_TAP_SYNC_URL,
    download_eso_dp_id,
    query_eso_harps_spectra,
    select_well_spaced_epochs,
    stage_eso_harps_star,
)
from prism_rv.data.gaia_dr4 import query_gaia_dr4_source, vet_gaia_dr4_astrometry
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.orbits import estimate_planet_mass_sini, fit_circular_semi_amplitude
from prism_rv.metrics import compute_gls_periodogram
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX
from prism_rv.visnir_model import PRISMRVVisNIRModel
from prism_rv.preprocess import (
    align_harps_fiber_offset as _align_harps_fiber_offset,
    compute_two_pass_template as _compute_two_pass_template,
    load_clean_orders as _load_clean_orders,
    select_clean_template_epochs as _select_clean_template_epochs,
)

NASA_EXOPLANET_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
SIMBAD_TAP_URLS = (
    "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
    "https://simbad.cds.unistra.fr/simbad/sim-tap/sync",
    "https://simbad.idia.ac.za/simbad/sim-tap/sync",
)
ANNUAL_HARMONIC_DAYS = (365.25, 182.625, 121.75, 91.3125)

# Pecaut & Mamajek (2013) approximate main-sequence masses (M_sun)
_SPTYPE_MASS_TABLE: dict[str, float] = {
    "F7": 1.21, "F8": 1.18, "F9": 1.14,
    "G0": 1.08, "G1": 1.05, "G2": 1.00, "G3": 0.99, "G4": 0.99,
    "G5": 0.98, "G6": 0.97, "G7": 0.96, "G8": 0.94, "G9": 0.90,
    "K0": 0.88, "K1": 0.86, "K2": 0.82, "K3": 0.78, "K4": 0.73,
    "K5": 0.70, "K6": 0.66, "K7": 0.63, "K8": 0.61, "K9": 0.59,
    "M0": 0.57, "M1": 0.50, "M2": 0.44, "M3": 0.37, "M4": 0.23, "M5": 0.16,
}

_EXCLUDED_SIMBAD_OTYPES = {
    "SB*", "EB*", "Ce*", "RR*", "Mi*", "TT*", "CV*", "Sy*", "WR*", "Be*", "cC*", "dS*", "LP*", "RG*",
}


def query_simbad_star_info(ra_deg: float, dec_deg: float, *, radius_deg: float = 0.02) -> dict[str, Any]:
    """Query SIMBAD TAP for spectral type, object type, and main ID near (ra, dec)."""
    cos_d = max(float(np.cos(np.deg2rad(dec_deg))), 0.1)
    dra = radius_deg / cos_d
    adql = (
        "SELECT TOP 5 main_id, sp_type, otype, ra, dec "
        "FROM basic "
        f"WHERE ra BETWEEN {ra_deg - dra:.6f} AND {ra_deg + dra:.6f} "
        f"AND dec BETWEEN {dec_deg - radius_deg:.6f} AND {dec_deg + radius_deg:.6f} "
        "AND sp_type IS NOT NULL"
    )
    for url in SIMBAD_TAP_URLS:
        try:
            r = requests.get(
                url,
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=15.0,
            )
            if r.status_code != 200:
                continue
            data = r.json().get("data", [])
            if not data:
                return {"main_id": "", "sp_type": "", "otype": "", "v_mag": None}
            # Pick closest match to (ra_deg, dec_deg)
            data.sort(
                key=lambda row: ((float(row[3]) - ra_deg) * cos_d) ** 2 + (float(row[4]) - dec_deg) ** 2
            )
            row = data[0]
            return {
                "main_id": str(row[0] or "").strip(),
                "sp_type": str(row[1] or "").strip(),
                "otype": str(row[2] or "").strip(),
                "v_mag": None,
            }
        except Exception:
            continue
    return {"main_id": "", "sp_type": "", "otype": "", "v_mag": None}


def is_sharp_lined_gk_dwarf(sp_type: str, otype: str) -> tuple[bool, float, str]:
    """Return ``(keep, est_mass_msun, reason)`` for EPRV planet-hunt suitability.

    Accepts late-F (F7-F9), G, K, and M dwarfs/subgiants (V, IV, or unspecified
    luminosity class), rejecting hot rapid rotators (O/B/A/F0-F6), evolved
    giants/supergiants (I/II/III), and known spectroscopic/eclipsing binaries
    or large-amplitude pulsators.
    """
    sp = (sp_type or "").strip()
    ot = (otype or "").strip()
    if ot in _EXCLUDED_SIMBAD_OTYPES:
        return False, 1.0, f"excluded otype={ot}"
    if not sp:
        return False, 1.0, "missing sp_type"

    sp_up = sp.upper()
    # Reject evolved giants/supergiants (keep V and IV)
    if ("III" in sp_up and "IV" not in sp_up) or "II" in sp_up.replace("III", "") or "IA" in sp_up or "IB" in sp_up:
        return False, 1.0, f"evolved giant/supergiant ({sp})"
    if sp_up.startswith(("O", "B", "A", "W", "C", "S", "D")):
        return False, 1.0, f"hot/non-FGKM star ({sp})"

    key = sp_up[:2]
    if len(key) == 2 and key in _SPTYPE_MASS_TABLE:
        return True, _SPTYPE_MASS_TABLE[key], f"ok ({sp})"
    # Handle e.g. 'G' or 'K' without subtype digit
    if sp_up[0] == "G":
        return True, 0.98, f"ok ({sp})"
    if sp_up[0] == "K":
        return True, 0.78, f"ok ({sp})"
    if sp_up[0] == "M":
        return True, 0.45, f"ok ({sp})"
    return False, 1.0, f"early/unsuitable spectral type ({sp})"


def check_nasa_exoplanet_archive(ra_deg: float, dec_deg: float, *, radius_deg: float = 0.02) -> list[str]:
    """Return confirmed planet names within ``radius_deg`` in NASA Exoplanet Archive."""
    adql = (
        "SELECT pl_name FROM pscomppars "
        f"WHERE ra BETWEEN {ra_deg - radius_deg:.5f} AND {ra_deg + radius_deg:.5f} "
        f"AND dec BETWEEN {dec_deg - radius_deg:.5f} AND {dec_deg + radius_deg:.5f}"
    )
    try:
        r = requests.get(
            NASA_EXOPLANET_TAP_URL,
            params={"query": adql, "format": "json"},
            timeout=25.0,
        )
        r.raise_for_status()
        data = r.json()
        return [str(row["pl_name"]) for row in data if "pl_name" in row]
    except Exception:
        return []


def discover_unconfirmed_harps_targets(
    out_json: Path,
    *,
    num_targets: int = 25,
    min_obs: int = 65,
    max_obs: int = 260,
    min_snr: float = 55.0,
    min_span_days: float = 700.0,
    require_sharp_gk: bool = True,
    filter_gaia_dr4_binaries: bool = True,
    max_ruwe: float = 1.4,
    exclude_coords: list[tuple[float, float]] | None = None,
    instrument_name: str = "HARPS",
) -> list[dict[str, Any]]:
    inst = str(instrument_name).strip().upper()
    print(
        f"Querying ESO Phase 3 TAP for multi-year high-SNR {inst} stars "
        f"(n={min_obs}..{max_obs}, SNR>={min_snr:.0f}, span>={min_span_days:.0f}d)...",
        flush=True,
    )
    adql = (
        "SELECT TOP 400 target_name, COUNT(*) AS n_obs, AVG(s_ra) AS ra, AVG(s_dec) AS dec, "
        "MIN(t_min) AS t0, MAX(t_min) AS t1, AVG(snr) AS snr_avg "
        "FROM ivoa.ObsCore "
        f"WHERE instrument_name='{inst}' AND dataproduct_type='spectrum' "
        f"AND snr >= {float(min_snr)} AND (target_name LIKE 'HD%' OR target_name LIKE 'GJ%' OR target_name LIKE 'HIP%' OR target_name LIKE 'LHS%' OR target_name LIKE 'CD%' OR target_name LIKE 'TOI%') "
        "GROUP BY target_name "
        f"HAVING COUNT(*) >= {int(min_obs)} AND COUNT(*) <= {int(max_obs)}"
    )
    resp = requests.get(
        ESO_TAP_SYNC_URL,
        params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": adql},
        timeout=90.0,
    )
    resp.raise_for_status()
    rows = [r for r in resp.json()["data"] if (float(r[5]) - float(r[4])) >= float(min_span_days)]
    # Prioritize long baseline & high SNR
    rows.sort(key=lambda r: (float(r[6]) * min(float(r[5]) - float(r[4]), 3000.0) / 3000.0), reverse=True)
    print(
        f"Found {len(rows)} ESO HARPS candidates. Cross-matching NASA Exoplanet Archive + SIMBAD spectral types...",
        flush=True,
    )

    selected: list[dict[str, Any]] = []
    seen_coords: list[tuple[float, float]] = list(exclude_coords or [])
    for row in rows:
        name, n_obs, ra, dec, t0, t1, snr_avg = row
        ra_f, dec_f = float(ra), float(dec)
        # Deduplicate same star & exclude previously scanned / training stars
        if any(abs(ra_f - r0) < 0.05 and abs(dec_f - d0) < 0.05 for r0, d0 in seen_coords):
            continue
        seen_coords.append((ra_f, dec_f))

        known = check_nasa_exoplanet_archive(ra_f, dec_f)
        if known:
            print(f"  [SKIP known host] {str(name):14s} | n={int(n_obs):3d} | known: {', '.join(known[:3])}", flush=True)
            continue

        simbad = query_simbad_star_info(ra_f, dec_f)
        est_mass = 1.0
        if require_sharp_gk:
            keep, est_mass, reason = is_sharp_lined_gk_dwarf(simbad["sp_type"], simbad["otype"])
            if not keep:
                print(
                    f"  [SKIP spectral ] {str(name):14s} | n={int(n_obs):3d} | {reason}",
                    flush=True,
                )
                continue

        gaia_src = query_gaia_dr4_source(ra_f, dec_f)
        gaia_vet = vet_gaia_dr4_astrometry(gaia_src, max_ruwe=max_ruwe)
        if filter_gaia_dr4_binaries and not gaia_vet["is_single_star_ok"]:
            print(
                f"  [SKIP gaia_dr4 ] {str(name):14s} | n={int(n_obs):3d} | {', '.join(gaia_vet['flags'])}",
                flush=True,
            )
            continue

        star_id = str(name).strip().replace(" ", "_")
        entry = {
            "star_id": star_id,
            "target_name": str(name).strip(),
            "simbad_id": simbad["main_id"],
            "sp_type": simbad["sp_type"],
            "otype": simbad["otype"],
            "v_mag": simbad["v_mag"],
            "ra_deg": ra_f,
            "dec_deg": dec_f,
            "n_obs_eso": int(n_obs),
            "span_days": float(t1 - t0),
            "snr_avg": float(snr_avg),
            "stellar_mass_msun": float(est_mass),
            "known_planets_nasa": [],
            "gaia_dr4": gaia_src.to_dict() if gaia_src is not None else None,
            "gaia_dr4_vetting": gaia_vet,
        }
        selected.append(entry)
        print(
            f"  [UNCONFIRMED #{len(selected):2d}] {star_id:14s} | {simbad['sp_type']:10s} | M*={est_mass:.2f} Msun "
            f"| n={int(n_obs):3d} | span={t1 - t0:5.0f}d | snr={snr_avg:5.1f}",
            flush=True,
        )
        if len(selected) >= num_targets:
            break

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(f"\nSaved {len(selected)} sharp-lined unconfirmed HARPS targets to {out_json}", flush=True)
    return selected


def discover_unconfirmed_carmenes_targets(
    out_json: Path,
    *,
    num_targets: int = 25,
    min_obs: int = 45,
    max_obs: int = 260,
    filter_gaia_dr4_binaries: bool = True,
    max_ruwe: float = 1.4,
    exclude_coords: list[tuple[float, float]] | None = None,
) -> list[dict[str, Any]]:
    """Query GAVO CARMENES DR1 + NASA Exoplanet Archive + Gaia DR4 for unconfirmed M dwarfs."""
    print(f"Querying GAVO TAP carmenes.objects (nspect={min_obs}..{max_obs})...", flush=True)
    objs = query_carmenes_objects(min_obs=min_obs, max_obs=max_obs, limit=200)
    print(f"Found {len(objs)} CARMENES DR1 M dwarfs. Cross-matching NASA + Gaia DR4...", flush=True)

    selected: list[dict[str, Any]] = []
    seen_coords: list[tuple[float, float]] = list(exclude_coords or [])
    for obj in objs:
        ra_f, dec_f = float(obj["ra_deg"]), float(obj["dec_deg"])
        if not (np.isfinite(ra_f) and np.isfinite(dec_f)):
            continue
        if any(abs(ra_f - r0) < 0.05 and abs(dec_f - d0) < 0.05 for r0, d0 in seen_coords):
            continue
        seen_coords.append((ra_f, dec_f))

        rem = obj.get("remarks", "").lower()
        if any(tok in rem for tok in ("sb2", "sb1", "binary")):
            continue
        known = check_nasa_exoplanet_archive(ra_f, dec_f)
        if known:
            print(f"  [SKIP known host] {obj['karmn']:14s} | n={obj['nspect']:3d} | known: {', '.join(known[:3])}", flush=True)
            continue

        gaia_src = query_gaia_dr4_source(ra_f, dec_f)
        gaia_vet = vet_gaia_dr4_astrometry(gaia_src, max_ruwe=max_ruwe)
        if filter_gaia_dr4_binaries and not gaia_vet["is_single_star_ok"]:
            print(f"  [SKIP gaia_dr4 ] {obj['karmn']:14s} | {', '.join(gaia_vet['flags'])}", flush=True)
            continue

        entry = {
            "star_id": obj["karmn"],
            "karmn": obj["karmn"],
            "target_name": obj["name"] or obj["karmn"],
            "sp_type": f"M ({obj['teff_k']:.0f}K)",
            "teff_k": obj["teff_k"],
            "ra_deg": ra_f,
            "dec_deg": dec_f,
            "n_obs_carmenes": int(obj["nspect"]),
            "stellar_mass_msun": float(obj.get("mass_msun", 0.35)),
            "known_planets_nasa": [],
            "gaia_dr4": gaia_src.to_dict() if gaia_src is not None else None,
            "gaia_dr4_vetting": gaia_vet,
        }
        selected.append(entry)
        print(
            f"  [UNCONFIRMED #{len(selected):2d}] {obj['karmn']:14s} | Teff={obj['teff_k']:.0f}K | M*={entry['stellar_mass_msun']:.2f} Msun | n={obj['nspect']:3d}",
            flush=True,
        )
        if len(selected) >= num_targets:
            break

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(f"\nSaved {len(selected)} unconfirmed CARMENES M dwarfs to {out_json}", flush=True)
    return selected


def _vet_candidate(
    bjd: np.ndarray,
    rv_m_s: np.ndarray,
    flux_ord0: np.ndarray,
    dq_ord0: np.ndarray,
    grid: LogLambdaGridSpec,
    *,
    stellar_mass_msun: float = 1.0,
    fap_threshold: float = 1e-4,
    sub_fap_threshold: float = 0.05,
    min_k_m_s: float = 1.8,
    max_planets: int = 4,
    max_period_cap_days: float = 2500.0,
) -> dict[str, Any]:
    """Iterative multi-planet pre-whitening (up to 4 planets) + wide 2-2500 d search + rich triage."""
    rv = _align_harps_fiber_offset(bjd, rv_m_s)
    mad = max(1.4826 * float(np.median(np.abs(rv))), 0.5)
    good = np.abs(rv) <= 6.0 * mad
    if int(np.sum(good)) < 15:
        good = np.ones_like(rv, dtype=bool)
    b_g = bjd[good]
    r_init = rv[good] - float(np.mean(rv[good]))
    init_rms = float(np.std(r_init))
    span_days = float(b_g[-1] - b_g[0]) if b_g.size > 1 else 0.0
    max_p = max(20.0, min(float(max_period_cap_days), 0.85 * span_days))

    # Check CCF FWHM & BIS stellar-activity correlation on clean middle order
    tpl_1d = np.median(flux_ord0[good], axis=0)
    try:
        ind = compute_ccf_and_indicators(flux_ord0[good, None, :], tpl_1d, grid, dq_mask=dq_ord0[good, None, :])
        corr_fwhm = float(np.corrcoef(r_init, ind["fwhm_km_s"])[0, 1]) if np.std(ind["fwhm_km_s"]) > 1e-8 else 0.0
        corr_bis = float(np.corrcoef(r_init, ind["bis_m_s"])[0, 1]) if np.std(ind["bis_m_s"]) > 1e-8 else 0.0
    except Exception:
        corr_fwhm, corr_bis = 0.0, 0.0
    activity_flagged = max(abs(corr_fwhm), abs(corr_bis)) >= 0.45

    # Check secular linear RV drift (m/s/yr) for wide-orbit companions P > baseline
    t_yr = (b_g - float(np.mean(b_g))) / 365.25
    if span_days >= 300.0 and float(np.std(t_yr)) > 0.1:
        slope_coef = np.polyfit(t_yr, r_init, 1)
        slope_m_s_yr = float(slope_coef[0])
        r_detrend = r_init - np.polyval(slope_coef, t_yr)
        slope_snr = abs(slope_m_s_yr) * float(np.std(t_yr)) * np.sqrt(b_g.size) / max(float(np.std(r_detrend)), 0.5)
    else:
        slope_m_s_yr, slope_snr = 0.0, 0.0

    # Iterative multi-planet pre-whitening over [2.0, max_p] days
    r_cur = r_init.copy()
    vetted_planets: list[dict[str, Any]] = []
    subthreshold_signals: list[dict[str, Any]] = []
    first_gls: dict[str, Any] | None = None
    top_near_annual = False

    for _ in range(max_planets):
        gls = compute_gls_periodogram(b_g, r_cur, min_period_days=2.0, max_period_days=max_p, n_freqs=6000)
        if first_gls is None:
            first_gls = gls
        best_p = float(gls["best_period_days"])
        best_fap = float(gls["fap"])
        orb = fit_circular_semi_amplitude(b_g, r_cur, best_p)
        mass_info = estimate_planet_mass_sini(orb["k_hat_m_s"], best_p, stellar_mass_msun=stellar_mass_msun)
        near_annual = any(abs(best_p - h) <= 0.06 * h for h in ANNUAL_HARMONIC_DAYS)
        if len(vetted_planets) == 0 and len(subthreshold_signals) == 0:
            top_near_annual = near_annual

        sig_rec = {
            "period_days": best_p,
            "k_hat_m_s": float(orb["k_hat_m_s"]),
            "fap": best_fap,
            "power": float(gls["max_power"]),
            "near_annual_harmonic": near_annual,
            **mass_info,
        }

        if best_fap < fap_threshold and orb["k_hat_m_s"] >= min_k_m_s and not near_annual and not activity_flagged:
            vetted_planets.append(sig_rec)
            # Pre-whiten (subtract fitted circular orbit) to search for additional planets
            t_rel = b_g - float(b_g[0])
            phase = 2.0 * np.pi * t_rel / best_p
            design = np.column_stack([np.ones_like(phase), np.cos(phase), np.sin(phase)])
            coef, *_ = np.linalg.lstsq(design, r_cur, rcond=None)
            r_cur = r_cur - (design @ coef)
        else:
            if best_fap < sub_fap_threshold and orb["k_hat_m_s"] >= min(1.2, 0.75 * min_k_m_s):
                subthreshold_signals.append(sig_rec)
            break

    assert first_gls is not None
    top_p = vetted_planets[0]["period_days"] if vetted_planets else float(first_gls["best_period_days"])
    top_k = vetted_planets[0]["k_hat_m_s"] if vetted_planets else float(fit_circular_semi_amplitude(b_g, r_init, top_p)["k_hat_m_s"])
    top_fap = vetted_planets[0]["fap"] if vetted_planets else float(first_gls["fap"])
    top_mass = estimate_planet_mass_sini(top_k, top_p, stellar_mass_msun=stellar_mass_msun)

    # Rich 8-category scientific triage
    if len(vetted_planets) >= 2:
        status = "CONFIRMED_MULTI_PLANET_CANDIDATE"
    elif len(vetted_planets) == 1:
        status = "LONG_PERIOD_OR_TREND_CANDIDATE" if vetted_planets[0]["period_days"] > 200.0 else "STRONG_PLANET_CANDIDATE"
    elif top_fap < 1e-3 and activity_flagged:
        status = "ACTIVITY_OR_BLEND_SUSPECT"
    elif top_fap < 1e-3 and top_near_annual:
        status = "ANNUAL_ALIAS_SUSPECT"
    elif slope_snr >= 5.0 and abs(slope_m_s_yr) >= 2.0 and not activity_flagged:
        status = "LONG_PERIOD_OR_TREND_CANDIDATE"
    elif len(subthreshold_signals) > 0 and not activity_flagged and not top_near_annual:
        status = "FOLLOW_UP_SUBTHRESHOLD"
    elif init_rms >= 10.0 and not activity_flagged:
        status = "HIGH_SCATTER_UNRESOLVED"
    else:
        status = "QUIET_NO_SIGNAL"

    return {
        "status": status,
        "rv_rms_m_s": init_rms,
        "resid_rms_m_s": float(np.std(r_cur)),
        "num_planets_vetted": len(vetted_planets),
        "planets": vetted_planets,
        "subthreshold_signals": subthreshold_signals,
        "best_period_days": top_p,
        "k_hat_m_s": top_k,
        "gls_fap": top_fap,
        "gls_max_power": float(first_gls["max_power"]),
        "max_period_searched_days": max_p,
        "linear_drift_m_s_yr": slope_m_s_yr,
        "linear_drift_snr": float(slope_snr),
        "near_annual_harmonic": top_near_annual,
        "corr_rv_fwhm": corr_fwhm,
        "corr_rv_bis": corr_bis,
        **top_mass,
        "periods_days": first_gls["periods_days"],
        "power": first_gls["power"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-archive blind exoplanet hunt on unconfirmed ESO HARPS stars.")
    parser.add_argument("--targets-json", type=Path, default=REPO_ROOT / "configs/blind_hunt_targets.json")
    parser.add_argument("--discover-targets", action="store_true", help="Discover unconfirmed HARPS stars via ESO+NASA+SIMBAD TAP.")
    parser.add_argument("--num-targets", type=int, default=25)
    parser.add_argument("--min-obs", type=int, default=65)
    parser.add_argument("--max-obs", type=int, default=260)
    parser.add_argument("--min-snr", type=float, default=55.0)
    parser.add_argument("--min-span-days", type=float, default=700.0)
    parser.add_argument(
        "--exclude-json",
        type=Path,
        nargs="*",
        default=[],
        help="Optional target JSON file(s) whose coordinates should be excluded during --discover-targets.",
    )
    parser.add_argument("--instrument", type=str, default="HARPS", choices=["HARPS", "ESPRESSO", "CARMENES"])
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/eso_harps_blind_hunt")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data/eso_harps_fits_cache")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/prism_rv_v95_cahk.pt",
        help="Path to optical PRISM-RV checkpoint (default: v9.5 +Ca II H&K; falls back to v9-moe when Ca II H&K is absent).",
    )
    parser.add_argument(
        "--visnir-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/prism_rv_visnir_v1.pt",
        help="Path to PRISM-RV-VISNIR checkpoint used when --instrument CARMENES (default: prism_rv_visnir_v1.pt).",
    )
    parser.add_argument(
        "--fallback-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/prism_rv_v9_moe.pt",
        help="Optional 6-feature v9-moe fallback checkpoint used when a star lacks valid cahk_s_index.npy.",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/blind_hunt")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--no-gaia-dr4",
        action="store_true",
        help="Disable Gaia DR4 RUWE/NSS binary filtering during --discover-targets.",
    )
    parser.add_argument(
        "--max-ruwe",
        type=float,
        default=1.4,
        help="Maximum Gaia DR4 RUWE allowed during target discovery (default: 1.4).",
    )
    args = parser.parse_args()

    if args.discover_targets or not args.targets_json.exists():
        from prism_rv.data.eso_harps import DEFAULT_MIXED_COHORT
        exclude_coords: list[tuple[float, float]] = [(c.ra_deg, c.dec_deg) for c in DEFAULT_MIXED_COHORT]
        for ex_path in args.exclude_json:
            if ex_path.exists():
                for item in json.loads(ex_path.read_text(encoding="utf-8")):
                    if "ra_deg" in item and "dec_deg" in item:
                        exclude_coords.append((float(item["ra_deg"]), float(item["dec_deg"])))
        if args.instrument == "CARMENES":
            targets = discover_unconfirmed_carmenes_targets(
                args.targets_json,
                num_targets=args.num_targets,
                min_obs=args.min_obs,
                max_obs=args.max_obs,
                filter_gaia_dr4_binaries=not args.no_gaia_dr4,
                max_ruwe=args.max_ruwe,
                exclude_coords=exclude_coords,
            )
        else:
            targets = discover_unconfirmed_harps_targets(
                args.targets_json,
                num_targets=args.num_targets,
                min_obs=args.min_obs,
                max_obs=args.max_obs,
                min_snr=args.min_snr,
                min_span_days=args.min_span_days,
                filter_gaia_dr4_binaries=not args.no_gaia_dr4,
                max_ruwe=args.max_ruwe,
                exclude_coords=exclude_coords,
                instrument_name=args.instrument,
            )
        if args.discover_targets:
            return
    else:
        targets = json.loads(args.targets_json.read_text(encoding="utf-8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = LogLambdaGridSpec.from_instrument(HARPS, wave_min_angstrom=4200.0, wave_max_angstrom=6200.0, num_pixels=8192)

    is_carmenes = args.instrument == "CARMENES"
    ckpt_path = args.visnir_checkpoint if is_carmenes else args.checkpoint
    if not is_carmenes and not ckpt_path.exists() and args.fallback_checkpoint.exists():
        print(f"Primary checkpoint {ckpt_path} not found; using fallback {args.fallback_checkpoint}", flush=True)
        ckpt_path = args.fallback_checkpoint
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not (isinstance(state, dict) and "moe" in state and "f_scale" in state):
        raise ValueError(f"Checkpoint {ckpt_path} is not a valid PRISM-RV MoE checkpoint (missing 'moe'/'f_scale').")
    uses_cahk = bool(state.get("uses_cahk", False)) and not is_carmenes
    fallback_moe: BoundedMoELinearRV | None = None
    fallback_f_scale: torch.Tensor | None = None
    fallback_clean_idx: tuple[int, ...] = V9_MOE_CLEAN_IDX

    n_orders_ckpt = 15
    clean_idx = tuple(int(i) for i in state.get("clean_idx", V9_MOE_CLEAN_IDX))
    f_scale = state["f_scale"].to(device)
    n_feat_ckpt = int(f_scale.shape[-1])
    if is_carmenes:
        moe_model: BoundedMoELinearRV | PRISMRVVisNIRModel = PRISMRVVisNIRModel(n_features=n_feat_ckpt, n_experts=3).to(device)
    else:
        moe_model = BoundedMoELinearRV(n_features=n_feat_ckpt, n_experts=3).to(device)
    moe_model.load_state_dict(state["moe"], strict=True)
    moe_model.eval()
    dummy_tpl = torch.ones(n_orders_ckpt, int(grid.num_pixels), dtype=torch.float32)
    extractor = PhysicsInvariantRVModel(
        grid, dummy_tpl, num_orders=n_orders_ckpt, hidden_dim=0, use_teff_conditioning=False, snr_gate_ref=0.0
    ).to(device).eval()
    if uses_cahk and args.fallback_checkpoint.exists() and args.fallback_checkpoint.resolve() != ckpt_path.resolve():
        fb_state = torch.load(args.fallback_checkpoint, map_location="cpu", weights_only=True)
        if isinstance(fb_state, dict) and "moe" in fb_state and "f_scale" in fb_state and not fb_state.get("uses_cahk", False):
            fallback_clean_idx = tuple(int(i) for i in fb_state.get("clean_idx", V9_MOE_CLEAN_IDX))
            fallback_f_scale = fb_state["f_scale"].to(device)
            fallback_moe = BoundedMoELinearRV(n_features=int(fallback_f_scale.shape[-1]), n_experts=3).to(device)
            fallback_moe.load_state_dict(fb_state["moe"], strict=True)
            fallback_moe.eval()
    if is_carmenes:
        tag = f"VISNIR ({sum(p.numel() for p in moe_model.parameters())}p, H-alpha+Ca II IRT)"
    else:
        tag = "v9.5 (+Ca II H&K, 24p)" if uses_cahk else f"v9-moe ({sum(p.numel() for p in moe_model.parameters())}p)"
    fb_msg = f" [fallback: {args.fallback_checkpoint.name}]" if fallback_moe is not None else ""
    print(f"Loaded PRISM-RV {tag} from {ckpt_path}{fb_msg}", flush=True)

    results: list[dict[str, Any]] = []
    plot_items: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for idx, t in enumerate(targets, 1):
        sid = t["star_id"]
        t0 = time.perf_counter()
        star_dir = args.data_dir / sid
        if not (star_dir / "manifest.json").exists():
            if is_carmenes:
                karmn = str(t.get("karmn", sid))
                print(f"\n[{idx}/{len(targets)}] Downloading & staging CARMENES {karmn}...", flush=True)
                star_cache = args.cache_dir / karmn
                cached_fits = sorted(star_cache.glob("*.fits")) if star_cache.exists() else []
                if len(cached_fits) >= 12:
                    fits_paths = cached_fits[: args.max_epochs]
                else:
                    rows = query_carmenes_spectra(karmn, min_snr=25.0, max_records=300)
                    chosen = select_well_spaced_carmenes(rows, max_epochs=args.max_epochs)
                    fits_paths = []
                    with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                        futs = [pool.submit(download_carmenes_fits, r["fits_url"], star_cache) for r in chosen]
                        for fut in as_completed(futs):
                            try:
                                fits_paths.append(fut.result())
                            except Exception:
                                pass
                if len(fits_paths) < 12:
                    print(f"  Skipping {karmn}: only {len(fits_paths)} CARMENES spectra available.", flush=True)
                    continue
                stage_carmenes_star(karmn, fits_paths, args.data_dir, pixels_per_order=2048, meta=t)
            else:
                print(f"\n[{idx}/{len(targets)}] Downloading & staging {sid} (RA={t['ra_deg']:.3f}, Dec={t['dec_deg']:.3f})...", flush=True)
                rows = query_eso_harps_spectra(
                    t["ra_deg"], t["dec_deg"], min_snr=50.0, max_records=1500, instrument_name=args.instrument
                )
                chosen = select_well_spaced_epochs(rows, max_epochs=args.max_epochs, min_spacing_days=0.5)
                star_cache = args.cache_dir / sid
                fits_paths = []
                skipped = 0
                with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
                    futs = [pool.submit(download_eso_dp_id, r["dp_id"], star_cache) for r in chosen]
                    for done_i, fut in enumerate(as_completed(futs), 1):
                        try:
                            fits_paths.append(fut.result())
                        except Exception:
                            skipped += 1
                        if done_i == 1 or done_i % 25 == 0 or done_i == len(chosen):
                            print(
                                f"    downloaded {len(fits_paths)}/{len(chosen)} (skipped {skipped} proprietary/err, {time.perf_counter() - t0:.1f}s)",
                                flush=True,
                            )
                if len(fits_paths) < 12:
                    print(f"  Skipping {sid}: only {len(fits_paths)} public spectra available.", flush=True)
                    continue
                ct = CohortTarget(sid, t["ra_deg"], t["dec_deg"], False, None, None, "Blind hunt target", float(t.get("stellar_mass_msun", 1.0)))
                stage_eso_harps_star(ct, fits_paths, args.data_dir, grid=grid, num_orders=16)

        st = RVMemmapStore(star_dir)
        flux, sig, dq, good_orders = _load_clean_orders(st)
        # Match checkpoint order count (15 clean orders)
        if flux.shape[1] > n_orders_ckpt:
            flux, sig, dq = flux[:, :n_orders_ckpt, :], sig[:, :n_orders_ckpt, :], dq[:, :n_orders_ckpt, :]
        bjd = np.asarray(st.bjd, dtype=np.float64)
        ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

        print(f"\n[{idx}/{len(targets)}] Hunting {sid} ({flux.shape[0]} epochs, span={bjd[-1] - bjd[0]:.0f}d, {flux.shape[1]} orders)...", flush=True)

        min_k_inst = 0.5 if args.instrument == "ESPRESSO" else 1.8
        clean_ep = _select_clean_template_epochs(flux, dq, order_snr=st.order_snr)
        # 1. SERVAL cross-check: unsupervised template-matching baseline (measures raw Doppler
        #    velocity without stellar-activity correction). Comparing SERVAL vs PRISM-RV verifies
        #    whether a candidate planet signal survives activity mitigation or was stellar jitter.
        tm = TemplateMatchingBaseline(st.grid).fit(flux[clean_ep], dq[clean_ep])
        rv_tm, _ = tm.predict(flux, sig, dq)
        drift_arr: np.ndarray | None = None
        if is_carmenes and (star_dir / "rv_drift_m_s.npy").exists():
            # Remove simultaneous Fabry-Perot instrumental drift measured on CARMENES fiber B
            drift_arr = np.asarray(np.load(star_dir / "rv_drift_m_s.npy"), dtype=np.float64).reshape(-1)
            if drift_arr.size == rv_tm.size:
                rv_tm = rv_tm - np.where(np.isfinite(drift_arr), drift_arr, 0.0)
        mid_o = min(7, flux.shape[1] - 1)
        res_tm = _vet_candidate(
            bjd, rv_tm, flux[:, mid_o, :], dq[:, mid_o, :], st.grid,
            stellar_mass_msun=float(t.get("stellar_mass_msun", 1.0)), min_k_m_s=min_k_inst,
        )

        # 2. Zero-shot PRISM-RV transfer:
        #    First build a 2-pass shifted median template (shifts every clean epoch back by -rv_tm
        #    before averaging so large planetary/binary RV swings don't smear out the line cores).
        tpl_target = _compute_two_pass_template(
            flux, sig, dq, st.grid, epoch_mask=clean_ep, v0_init=rv_tm
        ).unsqueeze(0).to(device)
        if is_carmenes:
            # Red-optical / M-dwarf path: uses linear blaze (poly_degree=1 avoids overfitting
            # broad TiO molecular bands), 8 clipped Gauss-Newton iters (rejects shifting tellurics),
            # and H-alpha + Ca II IRT chromospheric activity indices instead of blue Ca II H&K.
            ha_arr = np.asarray(np.load(star_dir / "halpha_index.npy"), dtype=np.float64) if (star_dir / "halpha_index.npy").exists() else None
            irt_arr = np.asarray(np.load(star_dir / "caii_irt_index.npy"), dtype=np.float64) if (star_dir / "caii_irt_index.npy").exists() else None
            ext_vn = PhysicsInvariantRVModel(
                st.grid, tpl_target[0].cpu(), num_orders=flux.shape[1], poly_degree=1, hidden_dim=0,
                adaptive_depth_bins=True, gn_iters=8,
            ).to(device).eval()
            base_off = flux.shape[1] - 15
            c_idx_star = tuple(i if i < 9 else i + base_off for i in clean_idx)
            assert isinstance(moe_model, PRISMRVVisNIRModel)
            rv_ncm = moe_model.predict_star(
                ext_vn, f_scale, flux, sig, dq, ec, tpl_target, device,
                clean_idx=c_idx_star, halpha_index=ha_arr, caii_irt_index=irt_arr, rv_drift_m_s=drift_arr,
            )
            engine_used = "VISNIR (H-alpha + Ca II IRT)"
        else:
            cahk_arr: np.ndarray | None = None
            cahk_snr_arr: np.ndarray | None = None
            has_valid_cahk = False
            cahk_path = star_dir / "cahk_s_index.npy"
            if uses_cahk and cahk_path.exists():
                loaded_cahk = np.asarray(np.load(cahk_path), dtype=np.float64).reshape(-1)
                if loaded_cahk.size == flux.shape[0] and int(np.sum(np.isfinite(loaded_cahk) & (loaded_cahk > 0.0))) >= 3:
                    cahk_arr = loaded_cahk
                    has_valid_cahk = True
            cahk_snr_path = star_dir / "cahk_snr.npy"
            if has_valid_cahk and cahk_snr_path.exists():
                loaded_snr = np.asarray(np.load(cahk_snr_path), dtype=np.float64).reshape(-1)
                if loaded_snr.size == flux.shape[0] and int(np.sum(np.isfinite(loaded_snr) & (loaded_snr > 0.0))) >= 3:
                    cahk_snr_arr = loaded_snr

            if uses_cahk and not has_valid_cahk and fallback_moe is not None and fallback_f_scale is not None:
                active_moe, active_scale, active_cidx = fallback_moe, fallback_f_scale, fallback_clean_idx
                engine_used = "v9-moe (fallback: no Ca II H&K)"
            else:
                active_moe, active_scale, active_cidx = moe_model, f_scale, clean_idx
                engine_used = "v9.5 (+Ca II H&K)" if (uses_cahk and has_valid_cahk) else ("v9.5 (no Ca II H&K)" if uses_cahk else "v9-moe")

            assert isinstance(active_moe, BoundedMoELinearRV)
            if flux.shape[1] != extractor.num_orders:
                ext_star = PhysicsInvariantRVModel(
                    st.grid, tpl_target[0].cpu(), num_orders=flux.shape[1], hidden_dim=0, use_teff_conditioning=False, snr_gate_ref=0.0
                ).to(device).eval()
                base_off = flux.shape[1] - 15
                c_idx_star = tuple(i if i < 9 else i + base_off for i in active_cidx)
                rv_ncm = active_moe.predict_star(
                    ext_star, active_scale, flux, sig, dq, ec, tpl_target, device,
                    clean_idx=c_idx_star, cahk_s_index=cahk_arr, cahk_snr=cahk_snr_arr, bjd=bjd,
                )
            else:
                rv_ncm = active_moe.predict_star(
                    extractor, active_scale, flux, sig, dq, ec, tpl_target, device,
                    clean_idx=active_cidx, cahk_s_index=cahk_arr, cahk_snr=cahk_snr_arr, bjd=bjd,
                )
        res_ncm = _vet_candidate(
            bjd, rv_ncm, flux[:, mid_o, :], dq[:, mid_o, :], st.grid,
            stellar_mass_msun=float(t.get("stellar_mass_msun", 1.0)), min_k_m_s=min_k_inst,
        )

        print(
            f"  SERVAL: {res_tm['status']:30s} | P={res_tm['best_period_days']:7.2f}d | K={res_tm['k_hat_m_s']:5.2f} m/s "
            f"| M*sin(i)={res_tm['m_sini_earth']:6.1f} M_E | FAP={res_tm['gls_fap']:.2e} | drift={res_tm['linear_drift_m_s_yr']:+.2f} m/s/yr ({res_tm['linear_drift_snr']:.1f}s)",
            flush=True,
        )
        print(
            f"  PRISM-RV [{engine_used}]: {res_ncm['status']:30s} | P={res_ncm['best_period_days']:7.2f}d | K={res_ncm['k_hat_m_s']:5.2f} m/s "
            f"| M*sin(i)={res_ncm['m_sini_earth']:6.1f} M_E [{res_ncm['planet_class']}] a={res_ncm['semi_major_axis_au']:.3f}AU "
            f"| FAP={res_ncm['gls_fap']:.2e} | drift={res_ncm['linear_drift_m_s_yr']:+.2f} m/s/yr ({res_ncm['linear_drift_snr']:.1f}s) "
            f"| corr(FWHM/BIS)={res_ncm['corr_rv_fwhm']:+.2f}/{res_ncm['corr_rv_bis']:+.2f}",
            flush=True,
        )

        results.append(
            {
                "star_id": sid,
                "sp_type": t.get("sp_type", ""),
                "stellar_mass_msun": float(t.get("stellar_mass_msun", 1.0)),
                "engine": engine_used,
                "num_epochs": int(flux.shape[0]),
                "span_days": float(bjd[-1] - bjd[0]),
                "gaia_dr4": t.get("gaia_dr4"),
                "gaia_dr4_vetting": t.get("gaia_dr4_vetting"),
                "serval_tm": {k: v for k, v in res_tm.items() if k not in ("periods_days", "power")},
                "ncm_rv_transfer": {k: v for k, v in res_ncm.items() if k not in ("periods_days", "power")},
            }
        )
        plot_items.append((sid, res_tm, res_ncm))
        # Incremental save after every star so long sweeps are crash-safe
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "hunt_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print ranked triage summary
    _PRIORITY = {
        "CONFIRMED_MULTI_PLANET_CANDIDATE": 0,
        "STRONG_PLANET_CANDIDATE": 1,
        "LONG_PERIOD_OR_TREND_CANDIDATE": 2,
        "FOLLOW_UP_SUBTHRESHOLD": 3,
        "HIGH_SCATTER_UNRESOLVED": 4,
        "ACTIVITY_OR_BLEND_SUSPECT": 5,
        "ANNUAL_ALIAS_SUSPECT": 6,
        "QUIET_NO_SIGNAL": 7,
    }
    ranked = sorted(
        results,
        key=lambda r: (_PRIORITY.get(r["ncm_rv_transfer"]["status"], 9), r["ncm_rv_transfer"]["gls_fap"]),
    )
    print("\n================ BLIND SWEEP RANKED TRIAGE ================", flush=True)
    for r in ranked:
        ncm = r["ncm_rv_transfer"]
        print(
            f"  {r['star_id']:14s} ({r.get('sp_type','?'):7s}) | {ncm['status']:32s} "
            f"| P={ncm['best_period_days']:7.2f}d | K={ncm['k_hat_m_s']:5.2f} m/s "
            f"| {ncm['m_sini_earth']:6.1f} M_E | FAP={ncm['gls_fap']:.2e} | n={r['num_epochs']:3d}",
            flush=True,
        )

    # Diagnostic periodogram grid
    n = len(plot_items)
    ncols = min(5 if n > 12 else 3, max(1, n))
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.4 * nrows), dpi=140)
    _HIGHLIGHT = {
        "CONFIRMED_MULTI_PLANET_CANDIDATE": "#d62728",
        "STRONG_PLANET_CANDIDATE": "#d62728",
        "LONG_PERIOD_OR_TREND_CANDIDATE": "#ff7f0e",
        "FOLLOW_UP_SUBTHRESHOLD": "#2ca02c",
    }
    for ax, (sid, r_tm, r_ncm) in zip(np.atleast_1d(axes).ravel(), plot_items):
        ax.semilogx(r_tm["periods_days"], r_tm["power"], color="#999999", lw=0.8, alpha=0.7, label="SERVAL")
        ax.semilogx(r_ncm["periods_days"], r_ncm["power"], color="#1f77b4", lw=1.1, label="PRISM-RV")
        ax.axvline(
            r_ncm["best_period_days"],
            color=_HIGHLIGHT.get(r_ncm["status"], "#888888"),
            ls="--",
            lw=1.0,
        )
        ax.set_title(
            f"{sid} [{r_ncm['status']}]\nP={r_ncm['best_period_days']:.2f}d | {r_ncm['m_sini_earth']:.1f} M_E | FAP={r_ncm['gls_fap']:.1e}",
            fontsize=7.5,
        )
        ax.set_xlabel("Period [d]", fontsize=7.5)
        ax.set_ylabel("GLS Power", fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=6.5)
        ax.grid(alpha=0.25)
    for ax in np.atleast_1d(axes).ravel()[n:]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(args.out_dir / "hunt_candidates.png")
    plt.close(fig)
    print(f"\nBlind hunt complete -> {args.out_dir / 'hunt_summary.json'} & {args.out_dir / 'hunt_candidates.png'}", flush=True)


if __name__ == "__main__":
    main()
