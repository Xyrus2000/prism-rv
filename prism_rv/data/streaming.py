"""Gate 1: Verified float32/float64 disk memmap store and PyTorch Dataset for RV spectra."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from prism_rv.contracts import (
    DatasetContract,
    LogLambdaGridSpec,
    assert_sufficient_disk_space,
)


_SCALAR_FIELDS = (
    "bjd",
    "berv_km_s",
    "lsf_fwhm_km_s",
    "airmass",
    "order_snr",
    "rv_true_m_s",
)


def write_rv_memmap_split(
    split_dir: Path | str,
    *,
    split_name: str,
    instrument_name: str,
    grid: LogLambdaGridSpec,
    flux_obs: np.ndarray,
    sigma_flux: np.ndarray,
    dq_mask: np.ndarray,
    bjd: np.ndarray,
    berv_km_s: np.ndarray,
    lsf_fwhm_km_s: np.ndarray,
    airmass: np.ndarray,
    order_snr: np.ndarray,
    rv_true_m_s: np.ndarray | None = None,
    flux_clean: np.ndarray | None = None,
    stellar_template: np.ndarray | None = None,
    contract: DatasetContract | None = None,
) -> Path:
    """Write one verified train/val/test split into float32/float64 disk memmaps."""
    contract = contract or DatasetContract()
    out_dir = Path(split_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    flux_obs = np.asarray(flux_obs)
    sigma_flux = np.asarray(sigma_flux)
    dq_mask = np.asarray(dq_mask)
    if flux_obs.ndim != 3:
        raise ValueError(f"flux_obs must have shape [N, O, L], got {flux_obs.shape}")
    if sigma_flux.shape != flux_obs.shape or dq_mask.shape != flux_obs.shape:
        raise ValueError("sigma_flux and dq_mask must match flux_obs shape")

    DatasetContract.validate_dtypes(flux_obs.dtype, "float64")
    if not (np.all(np.isfinite(flux_obs)) and np.all(np.isfinite(sigma_flux)) and np.all(np.isfinite(dq_mask))):
        raise ValueError("non-finite values detected in flux_obs / sigma_flux / dq_mask")

    n_epochs, n_orders, n_pixels = flux_obs.shape
    if n_pixels != grid.num_pixels:
        raise ValueError(f"flux_obs length {n_pixels} != grid.num_pixels {grid.num_pixels}")

    has_clean = flux_clean is not None
    n_arrays = 4 if has_clean else 3
    required_bytes = n_arrays * n_epochs * n_orders * n_pixels * 4 + 1024 * 1024
    assert_sufficient_disk_space(
        out_dir,
        required_bytes,
        headroom_bytes=int(contract.min_free_disk_gb * (1024**3)),
        label=f"rv-memmap-{split_name}",
    )

    def _save_mm(name: str, arr: np.ndarray) -> None:
        mm = np.memmap(out_dir / f"{name}.memmap", dtype=np.float32, mode="w+", shape=arr.shape)
        mm[:] = arr.astype(np.float32, copy=False)
        mm.flush()
        del mm

    _save_mm("flux_obs", flux_obs)
    _save_mm("sigma_flux", sigma_flux)
    _save_mm("dq_mask", dq_mask)
    if flux_clean is not None:
        fc = np.asarray(flux_clean)
        if fc.shape != flux_obs.shape:
            raise ValueError("flux_clean shape must match flux_obs")
        if not np.all(np.isfinite(fc)):
            raise ValueError("flux_clean contains non-finite values")
        _save_mm("flux_clean", fc)

    np.save(out_dir / "ln_lambda.npy", grid.ln_lambda_grid().astype(np.float64))

    rv_arr = np.zeros(n_epochs, dtype=np.float64) if rv_true_m_s is None else np.asarray(rv_true_m_s, dtype=np.float64)
    scalars = {
        "bjd": np.asarray(bjd, dtype=np.float64),
        "berv_km_s": np.asarray(berv_km_s, dtype=np.float64),
        "lsf_fwhm_km_s": np.asarray(lsf_fwhm_km_s, dtype=np.float64),
        "airmass": np.asarray(airmass, dtype=np.float64),
        "order_snr": np.asarray(order_snr, dtype=np.float64),
        "rv_true_m_s": rv_arr,
    }
    for k, v in scalars.items():
        if v.shape != (n_epochs,) or not np.all(np.isfinite(v)):
            raise ValueError(f"scalar {k} must have finite shape ({n_epochs},), got {v.shape}")
        np.save(out_dir / f"{k}.npy", v.astype(np.float64))

    has_template = stellar_template is not None
    if stellar_template is not None:
        np.save(out_dir / "stellar_template.npy", np.asarray(stellar_template, dtype=np.float32))

    manifest = {
        "split": split_name,
        "instrument": instrument_name,
        "num_epochs": int(n_epochs),
        "num_orders": int(n_orders),
        "num_pixels": int(n_pixels),
        "flux_dtype": "float32",
        "coord_dtype": "float64",
        "has_clean_target": has_clean,
        "has_stellar_template": has_template,
        "grid": asdict(grid),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


class RVMemmapStore:
    """Read-only handle to a staged float32/float64 RV memmap split."""

    def __init__(self, split_dir: Path | str) -> None:
        self.root = Path(split_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing manifest.json in {self.root}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        DatasetContract.validate_dtypes(self.manifest["flux_dtype"], self.manifest["coord_dtype"])

        self.num_epochs = int(self.manifest["num_epochs"])
        self.num_orders = int(self.manifest["num_orders"])
        self.num_pixels = int(self.manifest["num_pixels"])
        self.grid = LogLambdaGridSpec(**self.manifest["grid"])
        shape = (self.num_epochs, self.num_orders, self.num_pixels)

        self.flux_obs = np.memmap(self.root / "flux_obs.memmap", dtype=np.float32, mode="r", shape=shape)
        self.sigma_flux = np.memmap(self.root / "sigma_flux.memmap", dtype=np.float32, mode="r", shape=shape)
        self.dq_mask = np.memmap(self.root / "dq_mask.memmap", dtype=np.float32, mode="r", shape=shape)
        self.flux_clean = (
            np.memmap(self.root / "flux_clean.memmap", dtype=np.float32, mode="r", shape=shape)
            if self.manifest.get("has_clean_target", False)
            else None
        )
        self.ln_lambda = np.load(self.root / "ln_lambda.npy")
        for k in _SCALAR_FIELDS:
            setattr(self, k, np.load(self.root / f"{k}.npy"))
        self.stellar_template = (
            np.load(self.root / "stellar_template.npy")
            if self.manifest.get("has_stellar_template", False)
            else None
        )

    def __len__(self) -> int:
        return self.num_epochs


class RVMemmapDataset(Dataset):
    """PyTorch Dataset returning per-epoch spectra and physics conditioning tensors."""

    def __init__(self, split_dir: Path | str) -> None:
        self.store = RVMemmapStore(split_dir)

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.store
        flux_obs = torch.from_numpy(np.array(s.flux_obs[idx], dtype=np.float32, copy=True))
        sigma_flux = torch.from_numpy(np.array(s.sigma_flux[idx], dtype=np.float32, copy=True))
        dq_mask = torch.from_numpy(np.array(s.dq_mask[idx], dtype=np.float32, copy=True))
        pixel_cond = torch.cat([sigma_flux, dq_mask], dim=0)  # [2*O, L]
        epoch_cond = torch.tensor(
            [
                float(s.berv_km_s[idx]),
                float(s.lsf_fwhm_km_s[idx]),
                float(s.airmass[idx]),
                float(s.order_snr[idx]),
            ],
            dtype=torch.float32,
        )
        item = {
            "flux_obs": flux_obs,
            "sigma_flux": sigma_flux,
            "dq_mask": dq_mask,
            "pixel_cond": pixel_cond,
            "epoch_cond": epoch_cond,
            "bjd": torch.tensor(float(s.bjd[idx]), dtype=torch.float64),
            "berv_km_s": torch.tensor(float(s.berv_km_s[idx]), dtype=torch.float64),
            "rv_true_m_s": torch.tensor(float(s.rv_true_m_s[idx]), dtype=torch.float64),
        }
        if s.flux_clean is not None:
            item["flux_clean"] = torch.from_numpy(np.array(s.flux_clean[idx], dtype=np.float32, copy=True))
        return item
