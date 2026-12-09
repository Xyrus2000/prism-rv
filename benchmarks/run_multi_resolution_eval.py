"""Multi-resolution validation & fine-tuning for HARPS (115k), SOPHIE_HR (75k), ELODIE (42k), and SOPHIE_HE (40k).

Uses exact Fourier Gaussian LSF broadening (``convolve_to_instrument_lsf``) on real
staged HARPS spectra to compare:
  1. ``SERVAL`` baseline
  2. Pretrained ``PRISM-RV v9.5`` with fixed depth bins (legacy)
  3. Pretrained ``PRISM-RV v9.5`` with LSF-adaptive depth bins (new)
  4. Pretrained ``PRISM-RV v9.5 + EB`` (adaptive + 1-DOF EB gain)
  5. Multi-resolution fine-tuned ``PRISM-RV v9.5-multires`` (trained on chronological
     train splits across R={115k, 75k, 42k, 40k}, evaluated strictly out-of-sample)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.run_benchmarks import _load_models, robust_rms
from prism_rv import ELODIE, HARPS, SOPHIE_HE, SOPHIE_HR, TemplateMatchingBaseline
from prism_rv.data.ohp_spectrographs import convolve_to_instrument_lsf
from prism_rv.data.splits import make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore
from prism_rv.model import BoundedMoELinearRV, PhysicsInvariantRVModel, V9_MOE_CLEAN_IDX, compute_relative_cahk
from prism_rv.preprocess import load_clean_orders

RESOLUTIONS: list[tuple[str, float]] = [
    ("HARPS", HARPS.resolving_power),
    ("SOPHIE_HR", SOPHIE_HR.resolving_power),
    ("ELODIE", ELODIE.resolving_power),
    ("SOPHIE_HE", SOPHIE_HE.resolving_power),
]


def _load_star_bundle(star_dir: Path) -> dict[str, Any]:
    st = RVMemmapStore(star_dir)
    f, sig, dq, _ = load_clean_orders(st)
    f, sig, dq = f[:, :15], sig[:, :15], dq[:, :15]
    for o_i in range(f.shape[1]):
        ms = float(np.median(sig[:, o_i, :]))
        sig[:, o_i, :] = np.maximum(sig[:, o_i, :], max(1e-4, 0.25 * ms))
    bjd = np.asarray(st.bjd, dtype=np.float64)
    ec = np.stack([st.berv_km_s, st.lsf_fwhm_km_s, st.airmass, st.order_snr], axis=-1).astype(np.float32)
    cahk_path = star_dir / "cahk_s_index.npy"
    cahk_snr_path = star_dir / "cahk_snr.npy"
    cahk = np.asarray(np.load(cahk_path), dtype=np.float64) if cahk_path.exists() else None
    cahk_snr = np.asarray(np.load(cahk_snr_path), dtype=np.float64) if cahk_snr_path.exists() else None
    sp = make_time_disjoint_splits(bjd, train_frac=0.50, val_frac=0.10, min_split_gap_days=14.0)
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
        "cahk": cahk,
        "cahk_snr": cahk_snr,
        "tr": tr,
        "te": te,
    }


def _extract_train_tensors(
    bundles: list[dict[str, Any]],
    f_scale: torch.Tensor,
    device: torch.device,
) -> list[dict[str, torch.Tensor]]:
    samples = []
    for b in bundles:
        tr = b["tr"]
        for _inst_name, target_r in RESOLUTIONS:
            f_r, s_r = convolve_to_instrument_lsf(b["flux"], b["sig"], b["grid"], source_r=HARPS.resolving_power, target_r=target_r)
            tpl = torch.from_numpy(np.median(f_r[tr], axis=0)).float().unsqueeze(0).to(device)
            ext = PhysicsInvariantRVModel(
                b["grid"], tpl[0].cpu(), num_orders=f_r.shape[1], hidden_dim=0,
                use_teff_conditioning=False, snr_gate_ref=0.0, adaptive_depth_bins=True,
            ).to(device).eval()
            with torch.no_grad():
                v0_b, f_b = ext.extract_physics_features(
                    torch.from_numpy(f_r[tr]).to(device),
                    torch.from_numpy(s_r[tr]).to(device),
                    torch.from_numpy(b["dq"][tr]).to(device),
                    torch.from_numpy(b["ec"][tr]).to(device),
                )
            f6 = f_b[:, list(V9_MOE_CLEAN_IDX)]
            f6_c = torch.clamp(f6 - torch.median(f6, dim=0, keepdim=True).values, -10.0, 10.0)
            cahk_rel = compute_relative_cahk(
                b["cahk"][tr] if b["cahk"] is not None else None,
                f6_c.shape[0],
                cahk_snr=(b["cahk_snr"][tr] if b["cahk_snr"] is not None else None),
            )
            f_in = torch.cat([f6_c, torch.from_numpy(cahk_rel[:, None]).to(device)], dim=-1)
            z_val = float(np.clip((float((1.0 - tpl).mean().item()) - 0.12) / 0.05, -2.5, 2.5))
            samples.append(
                {
                    "x_norm": (f_in / f_scale.to(device)).detach(),
                    "v0": (v0_b - torch.median(v0_b)).detach(),
                    "z_teff": torch.full((f_in.shape[0],), z_val, device=device, dtype=torch.float32),
                    "snr": torch.from_numpy(np.clip(b["ec"][tr, 3], 10.0, 600.0).astype(np.float32)).to(device),
                }
            )
    return samples


def _finetune_multires(
    base_m95: BoundedMoELinearRV,
    f_scale: torch.Tensor,
    train_bundles: list[dict[str, Any]],
    device: torch.device,
    steps: int = 120,
    lr: float = 3e-3,
    l2_anchor: float = 0.05,
) -> BoundedMoELinearRV:
    """Fine-tune pretrained PRISM-RV v9.5 with L2 anchoring to base weights across R=40k..115k."""
    ft = BoundedMoELinearRV(n_features=base_m95.n_features, n_experts=base_m95.n_experts).to(device)
    ft.load_state_dict(base_m95.state_dict(), strict=True)
    ft.train()
    base_params = {k: v.detach().clone() for k, v in base_m95.named_parameters()}
    samples = _extract_train_tensors(train_bundles, f_scale, device)
    opt = torch.optim.Adam(ft.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device, dtype=torch.float64)
        for s in samples:
            dv = ft(s["x_norm"], s["z_teff"], s["snr"])
            resid = s["v0"] - dv
            resid = resid - torch.median(resid)
            loss = loss + F.smooth_l1_loss(resid, torch.zeros_like(resid), beta=2.0)
        loss = loss / max(len(samples), 1)
        reg = sum(((p - base_params[k]) ** 2).sum() for k, p in ft.named_parameters())
        (loss + l2_anchor * reg).backward()
        opt.step()
    ft.eval()
    return ft


def main() -> None:
    device = torch.device("cpu")
    _m90, _fs90, m95, fs95 = _load_models(device)

    star_dirs = sorted(p for p in (REPO_ROOT / "data/gaia_dr4_benchmark").glob("*") if (p / "manifest.json").exists())
    hd125 = REPO_ROOT / "data/hd125881_vetting/HD125881_HARPS"
    if (hd125 / "manifest.json").exists():
        star_dirs.append(hd125)
    bundles = [_load_star_bundle(d) for d in star_dirs]
    print(f"Loaded {len(bundles)} staged HARPS stars for multi-resolution evaluation.", flush=True)

    # Fine-tune on chronological train splits only (quiet/unknown stars; exclude known hosts)
    exclude_hosts = {"HD177565", "HD210277", "HD11964A", "HD125881_HARPS"}
    train_bundles = [b for b in bundles if b["star_id"] not in exclude_hosts]
    m95_ft = _finetune_multires(m95, fs95, train_bundles, device)

    # Save multi-resolution fine-tuned checkpoint
    ckpt_src = torch.load(REPO_ROOT / "checkpoints/prism_rv_v95_cahk.pt", map_location="cpu", weights_only=True)
    ckpt_out = {**ckpt_src, "moe": m95_ft.state_dict(), "multires_resolutions": [r for _, r in RESOLUTIONS]}
    out_ckpt = REPO_ROOT / "checkpoints/prism_rv_v95_multires.pt"
    torch.save(ckpt_out, out_ckpt)

    summary: dict[str, Any] = {}
    for inst_name, target_r in RESOLUTIONS:
        per_star: list[dict[str, Any]] = []
        for b in bundles:
            tr, te = b["tr"], b["te"]
            f_r, s_r = convolve_to_instrument_lsf(b["flux"], b["sig"], b["grid"], source_r=HARPS.resolving_power, target_r=target_r)
            tm = TemplateMatchingBaseline(b["grid"]).fit(f_r[tr], b["dq"][tr])
            rv_s_te, _ = tm.predict(f_r[te], s_r[te], b["dq"][te])

            tpl = torch.from_numpy(np.median(f_r[tr], axis=0)).float().unsqueeze(0).to(device)
            ext_fixed = PhysicsInvariantRVModel(b["grid"], tpl[0].cpu(), num_orders=f_r.shape[1], hidden_dim=0, adaptive_depth_bins=False).to(device).eval()
            ext_adapt = PhysicsInvariantRVModel(b["grid"], tpl[0].cpu(), num_orders=f_r.shape[1], hidden_dim=0, adaptive_depth_bins=True).to(device).eval()

            cahk_te = b["cahk"][te] if b["cahk"] is not None else None
            cahk_snr_te = b["cahk_snr"][te] if b["cahk_snr"] is not None else None
            rv_fixed = m95.predict_star(ext_fixed, fs95, f_r[te], s_r[te], b["dq"][te], b["ec"][te], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=cahk_te, cahk_snr=cahk_snr_te, bjd=b["bjd"][te])
            rv_adapt = m95.predict_star(ext_adapt, fs95, f_r[te], s_r[te], b["dq"][te], b["ec"][te], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=cahk_te, cahk_snr=cahk_snr_te, bjd=b["bjd"][te])
            rv_eb = m95.predict_star(ext_adapt, fs95, f_r[te], s_r[te], b["dq"][te], b["ec"][te], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=cahk_te, cahk_snr=cahk_snr_te, bjd=b["bjd"][te], eb_gain_tau=50.0)
            rv_ft = m95_ft.predict_star(ext_adapt, fs95, f_r[te], s_r[te], b["dq"][te], b["ec"][te], tpl, device, clean_idx=V9_MOE_CLEAN_IDX, cahk_s_index=cahk_te, cahk_snr=cahk_snr_te, bjd=b["bjd"][te])

            per_star.append(
                {
                    "star_id": b["star_id"],
                    "SERVAL": round(robust_rms(rv_s_te), 4),
                    "v95_fixed": round(robust_rms(rv_fixed), 4),
                    "v95_adaptive": round(robust_rms(rv_adapt), 4),
                    "v95_adaptive_EB": round(robust_rms(rv_eb), 4),
                    "v95_multires_ft": round(robust_rms(rv_ft), 4),
                }
            )
        med = {
            k: round(float(np.median([x[k] for x in per_star])), 4)
            for k in ("SERVAL", "v95_fixed", "v95_adaptive", "v95_adaptive_EB", "v95_multires_ft")
        }
        summary[inst_name] = {"resolving_power": target_r, "median_oos_rms_m_s": med, "per_star": per_star}
        print(
            f"  {inst_name:10s} (R={int(target_r):6d}) | "
            f"SERVAL={med['SERVAL']:.3f} | v95_fixed={med['v95_fixed']:.3f} | "
            f"v95_adapt={med['v95_adaptive']:.3f} | v95_EB={med['v95_adaptive_EB']:.3f} | v95_ft={med['v95_multires_ft']:.3f} m/s",
            flush=True,
        )

    out_dir = REPO_ROOT / "benchmarks/results_multires"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multires_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved multi-resolution benchmark -> {out_dir / 'multires_results.json'} & {out_ckpt}", flush=True)


if __name__ == "__main__":
    main()
