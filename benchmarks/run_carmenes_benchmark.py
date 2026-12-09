"""End-to-end CARMENES DR1 downloader, PRISM-RV-VISNIR trainer, and head-to-head benchmark.

Downloads a Gaia-DR4-vetted CARMENES DR1 M-dwarf cohort from GAVO TAP across:
  - ``train_quiets`` (6 stars): chronological train splits train the 27-param
    ``PRISMRVVisNIRModel``; evaluated strictly out-of-sample on chronological test splits.
  - ``heldout_quiets`` (3 stars): 100%-unseen zero-shot OOS test evaluation.
  - ``heldout_hosts`` (3 stars): 100%-unseen confirmed M-dwarf planet hosts (pre-whitened RMS).

Saves:
  - ``checkpoints/prism_rv_visnir_v1.pt``
  - ``benchmarks/results_carmenes/benchmark_results.json``
  - ``benchmarks/results_carmenes/BENCHMARK_REPORT.md``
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
import torch
from torch.nn import functional as F

from benchmarks.methods import (
    CCFLinearDecorrMethod,
    LineByLineMethod,
    SCALPELSMethod,
    YARARALiteMethod,
    compute_multiorder_ccf_and_indicators,
)
from benchmarks.run_benchmarks import iterative_planet_search, robust_rms
from prism_rv import PRISMRVVisNIRModel, PhysicsInvariantRVModel, TemplateMatchingBaseline, V9_MOE_CLEAN_IDX
from prism_rv.data.carmenes import (
    download_carmenes_fits,
    query_carmenes_objects,
    query_carmenes_spectra,
    select_well_spaced_carmenes,
    stage_carmenes_star,
)
from prism_rv.data.gaia_dr4 import query_gaia_dr4_source, vet_gaia_dr4_astrometry
from prism_rv.data.splits import make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.visnir_model import VISNIR_FEATURE_NAMES, compute_relative_index
from scripts.hunt_exoplanets import check_nasa_exoplanet_archive


def build_carmenes_cohort(
    out_json: Path,
    *,
    n_train_quiets: int = 6,
    n_heldout_quiets: int = 3,
    n_heldout_hosts: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Query GAVO CARMENES DR1 + NASA Exoplanet Archive + Gaia DR4 to build a 3-split cohort."""
    print("Querying GAVO TAP carmenes.objects for multi-epoch M dwarfs...", flush=True)
    objs = query_carmenes_objects(min_obs=45, max_obs=260, limit=120)
    print(f"Found {len(objs)} CARMENES DR1 objects. Stratifying via NASA + Gaia DR4...", flush=True)

    cohort: dict[str, list[dict[str, Any]]] = {"train_quiets": [], "heldout_quiets": [], "heldout_hosts": []}
    need_quiets = n_train_quiets + n_heldout_quiets
    quiets_all: list[dict[str, Any]] = []

    for obj in objs:
        if len(quiets_all) >= need_quiets and len(cohort["heldout_hosts"]) >= n_heldout_hosts:
            break
        ra_f, dec_f = obj["ra_deg"], obj["dec_deg"]
        if not (np.isfinite(ra_f) and np.isfinite(dec_f)):
            continue
        # Skip known binaries noted in CARMENES remarks
        rem = obj.get("remarks", "").lower()
        if any(tok in rem for tok in ("sb2", "sb1", "binary")):
            continue

        gaia_src = query_gaia_dr4_source(ra_f, dec_f)
        gaia_vet = vet_gaia_dr4_astrometry(gaia_src, max_ruwe=1.4)
        if gaia_vet["available"] and not gaia_vet["is_single_star_ok"]:
            continue

        known = check_nasa_exoplanet_archive(ra_f, dec_f)
        entry = {
            **obj,
            "known_planets_nasa": known,
            "gaia_dr4": gaia_src.to_dict() if gaia_src is not None else None,
            "gaia_dr4_vetting": gaia_vet,
        }
        if known and len(cohort["heldout_hosts"]) < n_heldout_hosts:
            cohort["heldout_hosts"].append(entry)
            print(f"  [host  #{len(cohort['heldout_hosts'])}] {obj['karmn']:11s} (Teff={obj['teff_k']:.0f}K, n={obj['nspect']}) | {known[:2]}", flush=True)
        elif not known and len(quiets_all) < need_quiets:
            quiets_all.append(entry)
            print(f"  [quiet #{len(quiets_all)}] {obj['karmn']:11s} (Teff={obj['teff_k']:.0f}K, n={obj['nspect']})", flush=True)

    # Interleave Teff across train_quiets and heldout_quiets so both span early-to-late M
    quiets_all.sort(key=lambda x: x["teff_k"])
    for idx, q in enumerate(quiets_all):
        if len(cohort["heldout_quiets"]) < n_heldout_quiets and idx % 3 == 1:
            cohort["heldout_quiets"].append(q)
        elif len(cohort["train_quiets"]) < n_train_quiets:
            cohort["train_quiets"].append(q)
        else:
            cohort["heldout_quiets"].append(q)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(cohort, indent=2), encoding="utf-8")
    return cohort


def _download_and_stage(
    entry: dict[str, Any],
    data_dir: Path,
    cache_dir: Path,
    *,
    max_epochs: int = 35,
) -> Path | None:
    karmn = entry["karmn"]
    star_dir = data_dir / karmn
    if (star_dir / "manifest.json").exists():
        return star_dir
    star_cache = cache_dir / karmn
    cached_fits = sorted(star_cache.glob("*.fits")) if star_cache.exists() else []
    if len(cached_fits) >= 16:
        return stage_carmenes_star(karmn, cached_fits[:max_epochs], data_dir, pixels_per_order=2048, meta=entry)
    try:
        rows = query_carmenes_spectra(karmn, min_snr=25.0, max_records=200)
    except Exception:
        return None
    chosen = select_well_spaced_carmenes(rows, max_epochs=max_epochs)
    if len(chosen) < 16:
        print(f"  Skipping {karmn}: only {len(chosen)} spectra >= SNR 25.", flush=True)
        return None
    fits_paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(download_carmenes_fits, r["fits_url"], star_cache) for r in chosen]
        for fut in as_completed(futs):
            try:
                fits_paths.append(fut.result())
            except Exception:
                pass
    if len(fits_paths) < 16:
        print(f"  Skipping {karmn}: only {len(fits_paths)} FITS downloaded.", flush=True)
        return None
    return stage_carmenes_star(karmn, fits_paths, data_dir, pixels_per_order=2048, meta=entry)


def _load_staged(star_dir: Path) -> dict[str, Any]:
    st = RVMemmapStore(star_dir)
    f = np.asarray(st.flux_obs, dtype=np.float32).copy()
    sig = np.asarray(st.sigma_flux, dtype=np.float32).copy()
    dq = np.asarray(st.dq_mask, dtype=np.float32).copy()
    for o_i in range(f.shape[1]):
        ms = float(np.median(sig[:, o_i, :]))
        sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * ms))
    bjd = np.asarray(st.bjd, dtype=np.float64)
    ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
    ha = np.asarray(np.load(star_dir / "halpha_index.npy"), dtype=np.float64) if (star_dir / "halpha_index.npy").exists() else None
    irt = np.asarray(np.load(star_dir / "caii_irt_index.npy"), dtype=np.float64) if (star_dir / "caii_irt_index.npy").exists() else None
    drift = np.asarray(np.load(star_dir / "rv_drift_m_s.npy"), dtype=np.float64) if (star_dir / "rv_drift_m_s.npy").exists() else None
    sp = make_time_disjoint_splits(bjd, train_frac=0.55, val_frac=0.10, min_split_gap_days=10.0)
    tr, te = sp.train, np.concatenate([sp.val, sp.test])
    if tr.size < 8 or te.size < 6:
        mid = f.shape[0] // 2
        tr, te = np.arange(mid), np.arange(mid, f.shape[0])
    return {
        "star_id": star_dir.name,
        "grid": st.grid,
        "flux": f,
        "sig": sig,
        "dq": dq,
        "bjd": bjd,
        "ec": ec,
        "ha": ha,
        "irt": irt,
        "drift": drift,
        "tr": tr,
        "te": te,
    }


def train_visnir_model(
    train_bundles: list[dict[str, Any]],
    device: torch.device,
    *,
    steps: int = 250,
    lr: float = 0.01,
    weight_decay: float = 0.10,
) -> tuple[PRISMRVVisNIRModel, torch.Tensor]:
    """Train the 27-parameter PRISM-RV-VISNIR model strictly on chronological train splits."""
    raw_samples = []
    all_feats = []
    for b in train_bundles:
        tr = b["tr"]
        tpl = torch.from_numpy(np.median(b["flux"][tr], axis=0)).float().unsqueeze(0).to(device)
        ext = PhysicsInvariantRVModel(
            b["grid"], tpl[0].cpu(), num_orders=b["flux"].shape[1], poly_degree=1, hidden_dim=0, adaptive_depth_bins=True, gn_iters=8
        ).to(device).eval()
        with torch.no_grad():
            v0_b, f_b = ext.extract_physics_features(
                torch.from_numpy(b["flux"][tr]).to(device),
                torch.from_numpy(b["sig"][tr]).to(device),
                torch.from_numpy(b["dq"][tr]).to(device),
                torch.from_numpy(b["ec"][tr]).to(device),
            )
        f6 = f_b[:, list(V9_MOE_CLEAN_IDX)]
        f6_c = torch.clamp(f6 - torch.median(f6, dim=0, keepdim=True).values, -10.0, 10.0)
        ha_rel = compute_relative_index(b["ha"][tr] if b["ha"] is not None else None, f6_c.shape[0])
        irt_rel = compute_relative_index(b["irt"][tr] if b["irt"] is not None else None, f6_c.shape[0])
        f_in = torch.cat([f6_c, torch.from_numpy(np.stack([ha_rel, irt_rel], axis=-1)).to(device)], dim=-1)

        v0_np = v0_b.cpu().numpy()
        if b["drift"] is not None:
            dr = b["drift"][tr]
            v0_np = v0_np - np.where(np.isfinite(dr), dr, 0.0)
        # Skip extreme high-scatter stars (>25 m/s) during quiet-star training
        if robust_rms(v0_np) > 25.0:
            continue
        v0_t = torch.from_numpy(v0_np - np.median(v0_np)).to(device=device, dtype=torch.float64)
        z_val = PRISMRVVisNIRModel.template_coolness_proxy(tpl)
        all_feats.append(f_in.cpu())
        raw_samples.append(
            {
                "f_in": f_in.detach(),
                "v0": v0_t.detach(),
                "z_cool": torch.full((f_in.shape[0],), z_val, device=device, dtype=torch.float32),
                "snr": torch.from_numpy(np.clip(b["ec"][tr, 3], 10.0, 400.0).astype(np.float32)).to(device),
            }
        )

    cat_f = torch.cat(all_feats, dim=0)
    mad = 1.4826 * torch.median(torch.abs(cat_f - torch.median(cat_f, dim=0, keepdim=True).values), dim=0, keepdim=True).values
    f_scale = torch.clamp(mad, min=1e-3).to(device)

    model = PRISMRVVisNIRModel(n_features=8, n_experts=3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device, dtype=torch.float64)
        for s in raw_samples:
            dv = model(s["f_in"] / f_scale, s["z_cool"], s["snr"])
            resid = s["v0"] - dv
            resid = resid - torch.median(resid)
            loss = loss + F.smooth_l1_loss(resid, torch.zeros_like(resid), beta=2.5)
        loss = loss / max(len(raw_samples), 1)
        reg = weight_decay * (model.expert_weights ** 2).sum()
        (loss + reg).backward()
        opt.step()
    model.eval()
    return model, f_scale.cpu()


def _evaluate_star(
    b: dict[str, Any],
    category: str,
    model: PRISMRVVisNIRModel,
    f_scale: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    f, sig, dq, bjd, ec, tr, te = b["flux"], b["sig"], b["dq"], b["bjd"], b["ec"], b["tr"], b["te"]
    dr_tr = np.where(np.isfinite(b["drift"][tr]), b["drift"][tr], 0.0) if b["drift"] is not None else 0.0
    dr_te = np.where(np.isfinite(b["drift"][te]), b["drift"][te], 0.0) if b["drift"] is not None else 0.0

    tm = TemplateMatchingBaseline(b["grid"]).fit(f[tr], dq[tr])
    rv_s_tr = tm.predict(f[tr], sig[tr], dq[tr])[0] - dr_tr
    rv_s_te = tm.predict(f[te], sig[te], dq[te])[0] - dr_te
    rv_s_all = np.concatenate([rv_s_tr, rv_s_te])

    lbl = LineByLineMethod(b["grid"]).fit(f[tr], dq[tr])
    rv_lbl_te = lbl.predict(f[te], sig[te], dq[te]) - dr_te
    rv_lbl_all = np.concatenate([lbl.predict(f[tr], sig[tr], dq[tr]) - dr_tr, rv_lbl_te])

    ccf_ord = list(range(f.shape[1]))
    tpl_ccf = np.median(f[tr][:, ccf_ord, :], axis=0)
    try:
        ind_tr = compute_multiorder_ccf_and_indicators(f[tr][:, ccf_ord, :], tpl_ccf, b["grid"], dq_mask=dq[tr][:, ccf_ord, :])
        ind_te = compute_multiorder_ccf_and_indicators(f[te][:, ccf_ord, :], tpl_ccf, b["grid"], dq_mask=dq[te][:, ccf_ord, :])
        ccf_m = CCFLinearDecorrMethod(b["grid"]).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
        rv_ccf_te = ccf_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
        rv_ccf_all = np.concatenate([ccf_m.predict(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr), rv_ccf_te])

        sc_m = SCALPELSMethod(b["grid"], n_components=4).fit(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr)
        rv_sc_te = sc_m.predict(f[te], dq[te], sig[te], rv_base=rv_s_te, ccf_ind=ind_te)
        rv_sc_all = np.concatenate([sc_m.predict(f[tr], dq[tr], sig[tr], rv_base=rv_s_tr, ccf_ind=ind_tr), rv_sc_te])
    except Exception:
        rv_ccf_te, rv_ccf_all = rv_s_te, rv_s_all
        rv_sc_te, rv_sc_all = rv_s_te, rv_s_all

    y_m = YARARALiteMethod(b["grid"], n_components=4).fit(f[tr], rv_s_tr, dq[tr])
    rv_y_te = y_m.predict(f[te], rv_s_te, dq[te])
    rv_y_all = np.concatenate([y_m.predict(f[tr], rv_s_tr, dq[tr]), rv_y_te])

    tpl = torch.from_numpy(np.median(f[tr], axis=0)).float().unsqueeze(0).to(device)
    ext = PhysicsInvariantRVModel(
        b["grid"], tpl[0].cpu(), num_orders=f.shape[1], poly_degree=1, hidden_dim=0, adaptive_depth_bins=True, gn_iters=8
    ).to(device).eval()

    t0 = time.perf_counter()
    rv_vn_te = model.predict_star(
        ext, f_scale, f[te], sig[te], dq[te], ec[te], tpl, device,
        halpha_index=(b["ha"][te] if b["ha"] is not None else None),
        caii_irt_index=(b["irt"][te] if b["irt"] is not None else None),
        rv_drift_m_s=(b["drift"][te] if b["drift"] is not None else None),
    )
    rv_vn_all = np.concatenate([
        model.predict_star(
            ext, f_scale, f[tr], sig[tr], dq[tr], ec[tr], tpl, device,
            halpha_index=(b["ha"][tr] if b["ha"] is not None else None),
            caii_irt_index=(b["irt"][tr] if b["irt"] is not None else None),
            rv_drift_m_s=(b["drift"][tr] if b["drift"] is not None else None),
        ),
        rv_vn_te,
    ])
    t_visnir = time.perf_counter() - t0

    rv_eb_te = model.predict_star(
        ext, f_scale, f[te], sig[te], dq[te], ec[te], tpl, device,
        halpha_index=(b["ha"][te] if b["ha"] is not None else None),
        caii_irt_index=(b["irt"][te] if b["irt"] is not None else None),
        rv_drift_m_s=(b["drift"][te] if b["drift"] is not None else None),
        eb_gain_tau=50.0,
    )
    rv_eb_all = np.concatenate([
        model.predict_star(
            ext, f_scale, f[tr], sig[tr], dq[tr], ec[tr], tpl, device,
            halpha_index=(b["ha"][tr] if b["ha"] is not None else None),
            caii_irt_index=(b["irt"][tr] if b["irt"] is not None else None),
            rv_drift_m_s=(b["drift"][tr] if b["drift"] is not None else None),
            eb_gain_tau=50.0,
        ),
        rv_eb_te,
    ])

    b_all = np.concatenate([bjd[tr], bjd[te]])
    preds_te = {
        "SERVAL": rv_s_te,
        "LBL": rv_lbl_te,
        "CCF_Linear_Decorr": rv_ccf_te,
        "SCALPELS": rv_sc_te,
        "YARARA_Lite": rv_y_te,
        "PRISM_RV_VISNIR": rv_vn_te,
        "PRISM_RV_VISNIR_EB": rv_eb_te,
    }
    preds_all = {
        "SERVAL": rv_s_all,
        "LBL": rv_lbl_all,
        "CCF_Linear_Decorr": rv_ccf_all,
        "SCALPELS": rv_sc_all,
        "YARARA_Lite": rv_y_all,
        "PRISM_RV_VISNIR": rv_vn_all,
        "PRISM_RV_VISNIR_EB": rv_eb_all,
    }

    methods: dict[str, Any] = {}
    for name in preds_te:
        pw = iterative_planet_search(b_all, preds_all[name], max_planets=3 if category == "heldout_hosts" else 2)
        methods[name] = {
            "test_rms_m_s": round(robust_rms(preds_te[name]), 4),
            "prewhiten_resid_m_s": round(pw["resid_rms"], 4),
            "top_gls_fap": float(pw["fap"]),
        }
    return {
        "star_id": b["star_id"],
        "n_epochs": int(f.shape[0]),
        "t_visnir_s": round(t_visnir, 3),
        "methods": methods,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CARMENES DR1 downloader, PRISM-RV-VISNIR trainer & benchmark.")
    parser.add_argument("--cohort-json", type=Path, default=REPO_ROOT / "benchmarks/results_carmenes/cohort.json")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/carmenes_dr1")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "data/carmenes_fits_cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks/results_carmenes")
    parser.add_argument("--checkpoint-out", type=Path, default=REPO_ROOT / "checkpoints/prism_rv_visnir_v1.pt")
    parser.add_argument("--max-epochs", type=int, default=35)
    args = parser.parse_args()

    if args.cohort_json.exists():
        cohort = json.loads(args.cohort_json.read_text(encoding="utf-8"))
    else:
        cohort = build_carmenes_cohort(args.cohort_json)

    staged: dict[str, list[dict[str, Any]]] = {"train_quiets": [], "heldout_quiets": [], "heldout_hosts": []}
    for cat in ("train_quiets", "heldout_quiets", "heldout_hosts"):
        print(f"\n=== Downloading & staging CARMENES {cat} ===", flush=True)
        for entry in cohort.get(cat, []):
            sdir = _download_and_stage(entry, args.data_dir, args.cache_dir, max_epochs=args.max_epochs)
            if sdir is not None:
                b = _load_staged(sdir)
                b["meta"] = entry
                staged[cat].append(b)
                print(f"  staged {entry['karmn']:11s} (n={b['flux'].shape[0]}, Teff={entry['teff_k']:.0f}K)", flush=True)

    device = torch.device("cpu")
    print(f"\nTraining 27-param PRISM-RV-VISNIR on {len(staged['train_quiets'])} CARMENES M dwarfs...", flush=True)
    model, f_scale = train_visnir_model(staged["train_quiets"], device)
    args.checkpoint_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "moe": model.state_dict(),
            "f_scale": f_scale,
            "clean_idx": V9_MOE_CLEAN_IDX,
            "feature_names": VISNIR_FEATURE_NAMES,
            "instrument": "CARMENES_VISNIR",
        },
        args.checkpoint_out,
    )
    print(f"Saved checkpoint -> {args.checkpoint_out}", flush=True)

    results: dict[str, list[dict[str, Any]]] = {"train_quiets": [], "heldout_quiets": [], "heldout_hosts": []}
    for cat in ("train_quiets", "heldout_quiets", "heldout_hosts"):
        print(f"\n=== Benchmarking CARMENES {cat} ===", flush=True)
        key = "prewhiten_resid_m_s" if cat == "heldout_hosts" else "test_rms_m_s"
        for b in staged[cat]:
            res = _evaluate_star(b, cat, model, f_scale, device)
            res["teff_k"] = b["meta"].get("teff_k")
            res["known_planets_nasa"] = b["meta"].get("known_planets_nasa", [])
            results[cat].append(res)
            print(
                f"  {res['star_id']:11s} | n={res['n_epochs']:2d} | SERVAL={res['methods']['SERVAL'][key]:.3f} "
                f"| VISNIR={res['methods']['PRISM_RV_VISNIR'][key]:.3f} | VISNIR+EB={res['methods']['PRISM_RV_VISNIR_EB'][key]:.3f} m/s",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    m_names = ["SERVAL", "LBL", "CCF_Linear_Decorr", "SCALPELS", "YARARA_Lite", "PRISM_RV_VISNIR", "PRISM_RV_VISNIR_EB"]
    lines = [
        "# CARMENES DR1 PRISM-RV-VISNIR Benchmark Report",
        "",
        "27-parameter `PRISM-RV-VISNIR` (6 photospheric/Zeeman moments + fractional `H-alpha` + `Ca II IRT`, 3 cool-star experts) trained on chronological train splits of `train_quiets` and evaluated strictly out-of-sample.",
        "",
        "| Split | Metric | " + " | ".join(m_names) + " |",
        "|---|---|" + "|".join(["---:"] * len(m_names)) + "|",
    ]
    for cat in ("train_quiets", "heldout_quiets", "heldout_hosts"):
        items = results[cat]
        if not items:
            continue
        key = "prewhiten_resid_m_s" if cat == "heldout_hosts" else "test_rms_m_s"
        label = "Pre-whitened Resid RMS (m/s)" if cat == "heldout_hosts" else "OOS Test RMS (m/s)"
        vals = [f"{float(np.median([x['methods'][m][key] for x in items])):.3f}" for m in m_names]
        lines.append(f"| `{cat}` ({len(items)}) | {label} | " + " | ".join(vals) + " |")
    (args.out_dir / "BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved CARMENES benchmark report -> {args.out_dir / 'BENCHMARK_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
