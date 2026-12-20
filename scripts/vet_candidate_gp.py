"""Stage 2 temporal GP vetting for individual exoplanet candidates.

Runs zero-shot PRISM-RV (v9.5 +Ca II H&K, with automatic v9-moe fallback),
nightly-bins exposures, performs 4-model Bayesian comparison (Null vs. Circular
Keplerian vs. Pure Quasi-Periodic Rotation GP vs. Joint QP-GP + Planet), checks
chronological split-half phase coherence, blue-vs-red chromaticity, and
chromospheric/photospheric activity indicators (Ca II H&K, H-alpha, CCF FWHM/BIS).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prism_rv.astro_methods import compute_ccf_and_indicators
from prism_rv.backend import PRISMRVEngine, load_prism_rv_checkpoint, resolve_backend
from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.data.exoplanet_archives import check_known_exoplanets
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.metrics import compute_gls_periodogram, compute_window_function
from prism_rv.orbits import estimate_planet_mass_sini
from prism_rv.preprocess import (
    align_harps_fiber_offset,
    compute_two_pass_template,
    load_clean_orders,
    select_clean_template_epochs,
)
from prism_rv.vetting import (
    candidate_status_tag,
    chromatic_consistency,
    fit_stage2_models,
    format_candidate_filename,
    is_stage2_candidate,
    nightly_bin_rv,
    split_half_phase_coherence,
)


def _load_prism_engine(
    ckpt_path: Path, fallback_path: Path, backend: str = "auto"
) -> tuple[PRISMRVEngine, bool, PRISMRVEngine | None]:
    resolved = resolve_backend(backend)
    path = ckpt_path if (ckpt_path.exists() or ckpt_path.with_suffix(".json").exists()) else fallback_path
    eng = load_prism_rv_checkpoint(path, backend=resolved)
    uses_cahk = int(np.asarray(eng.f_scale).shape[-1]) > len(eng.clean_idx)

    fb_eng: PRISMRVEngine | None = None
    if uses_cahk and (fallback_path.exists() or fallback_path.with_suffix(".json").exists()):
        if fallback_path.resolve() != path.resolve():
            fb_eng = load_prism_rv_checkpoint(fallback_path, backend=resolved)
    return eng, uses_cahk, fb_eng


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Quasi-Periodic GP & multi-diagnostic candidate vetting.")
    parser.add_argument("--star-dir", type=Path, required=True, help="Path to staged RVMemmapStore star directory.")
    parser.add_argument("--period", type=float, default=None, help="Candidate period [days] (auto-detected via GLS if omitted).")
    parser.add_argument("--stellar-mass", type=float, default=1.0, help="Host stellar mass [M_sun].")
    parser.add_argument("--bin-days", type=float, default=0.3, help="Nightly binning window [days].")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Permutation bootstrap trials for GLS FAP.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/prism_rv_v95_cahk.pt"))
    parser.add_argument("--fallback-checkpoint", type=Path, default=Path("checkpoints/prism_rv_v9_moe.pt"))
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "numpy", "torch"],
        help="PRISM-RV compute core: 'numpy' (NumPy/SciPy), 'torch' (PyTorch), or 'auto' (default: auto).",
    )
    parser.add_argument(
        "--ra",
        type=float,
        default=None,
        help="Optional target RA [deg] for NASA + exoplanet.eu archive cross-check (read from manifest if omitted).",
    )
    parser.add_argument(
        "--dec",
        type=float,
        default=None,
        help="Optional target Dec [deg] for NASA + exoplanet.eu archive cross-check (read from manifest if omitted).",
    )
    parser.add_argument(
        "--star-name",
        type=str,
        default=None,
        help="Optional catalog star name for archive cross-check (defaults to --star-dir basename).",
    )
    parser.add_argument(
        "--allow-known-hosts",
        action="store_true",
        help="Continue Stage 2 vetting even if the star has known planets in NASA Exoplanet Archive or exoplanet.eu.",
    )
    parser.add_argument(
        "--skip-archive-check",
        action="store_true",
        help="Skip live NASA Exoplanet Archive + exoplanet.eu cross-checks (offline mode).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("runs/stage2_vetting"))
    args = parser.parse_args()

    backend = resolve_backend(args.backend)
    st = RVMemmapStore(args.star_dir)

    # Built-in NASA Exoplanet Archive + exoplanet.eu known-host guard
    meta = st.manifest.get("meta", {}) if isinstance(st.manifest, dict) else {}
    ra_deg = args.ra if args.ra is not None else (st.manifest.get("ra_deg") or meta.get("ra_deg"))
    dec_deg = args.dec if args.dec is not None else (st.manifest.get("dec_deg") or meta.get("dec_deg"))
    star_name = args.star_name or str(st.manifest.get("target_name") or meta.get("target_name") or args.star_dir.name)
    archive_report: dict[str, Any] | None = None
    is_known_host = False
    if not args.skip_archive_check:
        arch = check_known_exoplanets(
            ra_deg,
            dec_deg,
            star_name=star_name,
            candidate_period_days=args.period,
        )
        archive_report = arch.to_dict()
        is_known_host = arch.is_known_host
        if arch.is_known_host and not args.allow_known_hosts:
            print(
                f"[SKIP known host] {star_name} already has known planet(s) in NASA/exoplanet.eu: "
                f"{', '.join(arch.all_planet_names)} (pass --allow-known-hosts to vet anyway)."
            )
            args.out_dir.mkdir(parents=True, exist_ok=True)
            skip_tag = candidate_status_tag(is_candidate=True, is_known_host=True)
            out_json = args.out_dir / format_candidate_filename(
                args.star_dir.name, "stage2_vetting.json", is_candidate=True, is_known_host=True
            )
            out_json.write_text(
                json.dumps(
                    {
                        "star_id": args.star_dir.name,
                        "candidate_status_tag": skip_tag,
                        "skipped_known_host": True,
                        "known_planet_archives": archive_report,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return
    flux, sig, dq, _ = load_clean_orders(st)
    n_orders = min(15, flux.shape[1])
    flux, sig, dq = flux[:, :n_orders, :], sig[:, :n_orders, :], dq[:, :n_orders, :]
    bjd = np.asarray(st.bjd, dtype=np.float64)
    ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)

    primary_eng, uses_cahk, fb_eng = _load_prism_engine(
        args.checkpoint, args.fallback_checkpoint, backend=backend
    )
    cahk_path = args.star_dir / "cahk_s_index.npy"
    cahk_arr: np.ndarray | None = None
    has_cahk = False
    if cahk_path.exists():
        loaded = np.asarray(np.load(cahk_path), dtype=np.float64).reshape(-1)
        if loaded.size == flux.shape[0] and int(np.sum(np.isfinite(loaded) & (loaded > 0.0))) >= 3:
            cahk_arr = loaded
            has_cahk = True

    if uses_cahk and not has_cahk and fb_eng is not None:
        active_eng = fb_eng
        engine = f"PRISM-RV v9-moe (fallback, {backend})"
    else:
        active_eng = primary_eng
        engine = f"PRISM-RV v9.5 (+Ca II H&K, {backend})" if (uses_cahk and has_cahk) else f"PRISM-RV v9-moe ({backend})"

    clean_ep = select_clean_template_epochs(flux, dq, order_snr=st.order_snr)
    tpl = compute_two_pass_template(flux, sig, dq, st.grid, epoch_mask=clean_ep)
    tpl_np = tpl.detach().cpu().numpy() if hasattr(tpl, "detach") else np.asarray(tpl, dtype=np.float32)
    base_off = n_orders - 15
    c_idx_star = tuple(i if i < 9 else i + base_off for i in active_eng.clean_idx)
    rv_raw = active_eng.predict_star(
        st.grid, flux, sig, dq, ec, tpl_np, clean_idx=c_idx_star, cahk_s_index=cahk_arr, bjd=bjd
    )
    rv_aligned = align_harps_fiber_offset(bjd, rv_raw)

    # Nightly binning
    t_n, y_n, e_n = nightly_bin_rv(bjd, rv_aligned, bin_days=args.bin_days)
    span_d = float(t_n[-1] - t_n[0])
    max_p = max(20.0, min(2500.0, 0.85 * span_d))
    gls = compute_gls_periodogram(
        t_n, y_n, min_period_days=2.0, max_period_days=max_p, n_freqs=6000, n_bootstrap=args.n_bootstrap
    )
    win = compute_window_function(t_n, min_period_days=2.0, max_period_days=max_p, n_freqs=6000)
    cand_p = float(args.period) if args.period is not None else float(gls["best_period_days"])

    # 1. Stage 2 4-model BIC comparison (Null / Keplerian / Pure QP-GP / Joint QP-GP + Planet)
    models = fit_stage2_models(t_n, y_n, e_n, cand_p)
    best_p = models["keplerian_circular"]["period_days"]
    mass = estimate_planet_mass_sini(models["keplerian_circular"]["k_m_s"], best_p, stellar_mass_msun=args.stellar_mass)

    # 2. Split-half phase coherence
    split_coh = split_half_phase_coherence(t_n, y_n, best_p)

    # 3. Blue vs. red chromaticity via SERVAL on lower/upper order halves
    half_o = max(1, n_orders // 2)
    rv_b, _ = TemplateMatchingBaseline(st.grid).fit(flux[:, :half_o], dq[:, :half_o]).predict(flux[:, :half_o], sig[:, :half_o], dq[:, :half_o])
    rv_r, _ = TemplateMatchingBaseline(st.grid).fit(flux[:, half_o:], dq[:, half_o:]).predict(flux[:, half_o:], sig[:, half_o:], dq[:, half_o:])
    _, yb_n, _ = nightly_bin_rv(bjd, align_harps_fiber_offset(bjd, rv_b), bin_days=args.bin_days)
    _, yr_n, _ = nightly_bin_rv(bjd, align_harps_fiber_offset(bjd, rv_r), bin_days=args.bin_days)
    chrom = chromatic_consistency(t_n, yb_n, yr_n, best_p)

    # 4. Activity indicators (CCF FWHM, CCF BIS, optional Ca II H&K & H-alpha)
    mid_o = min(7, n_orders - 1)
    tpl_1d = np.median(flux[:, mid_o], axis=0)
    ind = compute_ccf_and_indicators(flux[:, mid_o : mid_o + 1], tpl_1d, st.grid, dq_mask=dq[:, mid_o : mid_o + 1])
    act_summary: dict[str, Any] = {}
    for name, arr in (("ccf_fwhm", ind["fwhm_km_s"]), ("ccf_bis", ind["bis_m_s"])):
        _, an, _ = nightly_bin_rv(bjd, arr, bin_days=args.bin_days)
        g_a = compute_gls_periodogram(t_n, an - np.mean(an), min_period_days=2.0, max_period_days=max_p, n_freqs=3000)
        act_summary[name] = {
            "pearson_r_with_rv": float(np.corrcoef(y_n, an)[0, 1]) if np.std(an) > 1e-8 else 0.0,
            "best_period_days": float(g_a["best_period_days"]),
            "gls_fap": float(g_a["fap"]),
        }
    for name, fname in (("cahk_s_index", "cahk_s_index.npy"), ("halpha_index", "halpha_index.npy")):
        fpath = args.star_dir / fname
        if fpath.exists():
            arr = np.asarray(np.load(fpath), dtype=np.float64).reshape(-1)
            fin = np.isfinite(arr)
            if int(np.sum(fin)) >= 10:
                ta, an, _ = nightly_bin_rv(bjd[fin], arr[fin], bin_days=args.bin_days)
                g_a = compute_gls_periodogram(ta, an - np.mean(an), min_period_days=2.0, max_period_days=max_p, n_freqs=3000)
                act_summary[name] = {
                    "best_period_days": float(g_a["best_period_days"]),
                    "gls_fap": float(g_a["fap"]),
                }

    is_cand = is_stage2_candidate(float(gls["fap"]), models)
    status_tag = candidate_status_tag(is_candidate=is_cand, is_known_host=is_known_host)

    report = {
        "star_id": args.star_dir.name,
        "candidate_status_tag": status_tag,
        "is_candidate": is_cand,
        "is_known_host": is_known_host,
        "engine": engine,
        "known_planet_archives": archive_report,
        "n_exposures": int(bjd.size),
        "n_nights": int(t_n.size),
        "span_days": span_d,
        "nightly_gls_best_period_days": float(gls["best_period_days"]),
        "nightly_gls_fap": float(gls["fap"]),
        "nightly_gls_bootstrap_fap": gls.get("bootstrap_fap"),
        "window_peak_period_days": float(win["peak_period_days"]),
        "window_peak_power": float(win["peak_power"]),
        "candidate_mass": mass,
        "stage2_models": models,
        "split_half_coherence": split_coh,
        "chromaticity": chrom,
        "activity_indicators": act_summary,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / format_candidate_filename(
        args.star_dir.name, "stage2_vetting.json", is_candidate=is_cand, is_known_host=is_known_host
    )
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Quick 2-panel diagnostic figure (GLS + window function & phase-folded RV)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160)
    ax1.semilogx(gls["periods_days"], gls["power"], color="#1f77b4", lw=1.0, label="GLS Power")
    ax1.semilogx(win["periods_days"], win["window_power"], color="#888888", lw=0.7, alpha=0.55, label="Window W(nu)")
    ax1.axvline(best_p, color="#d62728", ls="--", lw=1.1, label=f"P = {best_p:.3f} d")
    boot_str = f", boot={gls['bootstrap_fap']:.2e}" if "bootstrap_fap" in gls else ""
    ax1.set_title(f"{args.star_dir.name} Nightly GLS ({engine})\nBaluev FAP={gls['fap']:.2e}{boot_str}")
    ax1.set_xlabel("Period [d]")
    ax1.set_ylabel("GLS Power")
    ax1.legend()
    ax1.grid(alpha=0.25)

    phase = ((t_n - t_n[0]) / best_p) % 1.0
    mid = t_n.size // 2
    ax2.scatter(phase[:mid], y_n[:mid], s=22, color="#1f77b4", label="First half")
    ax2.scatter(phase[mid:], y_n[mid:], s=22, color="#d62728", label="Second half")
    ax2.set_title(
        f"Phase-Folded (K={models['keplerian_circular']['k_m_s']:.2f} m/s, {mass['m_sini_earth']:.1f} M_E)\n"
        f"dBIC(Kep-GP)={models['delta_bic_keplerian_vs_gp']:+.1f} | split dPhi={split_coh['delta_phase_deg']:.1f} deg"
    )
    ax2.set_xlabel("Orbital Phase")
    ax2.set_ylabel("PRISM-RV [m/s]")
    ax2.legend()
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    out_png = args.out_dir / format_candidate_filename(
        args.star_dir.name, "stage2_vetting.png", is_candidate=is_cand, is_known_host=is_known_host
    )
    fig.savefig(out_png)
    plt.close(fig)

    print(f"Stage 2 Vetting Complete for {args.star_dir.name} [{status_tag}] ({engine}):")
    print(f"  P = {best_p:.3f} d | K = {models['keplerian_circular']['k_m_s']:.2f} m/s | M sin i = {mass['m_sini_earth']:.1f} M_E")
    print(f"  BIC: Null={models['null']['bic']:.1f} | Kep={models['keplerian_circular']['bic']:.1f} | QP-GP={models['qp_gp']['bic']:.1f} (P_rot={models['qp_gp']['p_rot_days']:.1f}d) | GP+Pl={models['qp_gp_plus_planet']['bic']:.1f}")
    print(f"  Split-half dPhi = {split_coh['delta_phase_deg']:.1f} deg | Blue/Red ratio = {chrom['k_ratio_blue_over_red']:.2f} (dPhi={chrom['delta_phase_deg']:.1f} deg)")
    print(f"  Saved -> {out_json} & {out_png}")


if __name__ == "__main__":
    main()
