"""Selectable compute core for PRISM-RV: ``"numpy"`` (NumPy/SciPy) or ``"torch"`` (PyTorch).

Provides a single unified interface for loading checkpoints, building physics
feature extractors, and running zero-shot RV predictions on either backend:

- ``backend="numpy"``: Pure NumPy/SciPy core (zero PyTorch dependency, ~2.4x faster
  cold start, ~3.1x faster L-BFGS-B training, ~1.1x faster CPU inference on real
  8192-px HARPS spectra with multithreaded chunking, tiny portable ``.json``
  checkpoints).
- ``backend="torch"``: PyTorch core (enables CUDA GPU acceleration for large batch
  sweeps, native autograd for experimental differentiable models, and compatibility
  with PyTorch-based baselines such as ``WobbleMethod``).
- ``backend="auto"`` (default): Respects the ``PRISM_RV_BACKEND`` environment
  variable if set; otherwise selects ``"numpy"`` to avoid PyTorch import overhead.

See ``docs/BACKENDS.md`` for full benchmark comparisons and guidance on choosing
between cores.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np

from prism_rv.contracts import LogLambdaGridSpec
from prism_rv.numpy_engine import (
    BoundedMoELinearRVNP,
    PRISMRVVisNIRModelNP,
    PhysicsInvariantExtractorNP,
    V9_MOE_CLEAN_IDX,
)

BackendName = Literal["auto", "numpy", "torch"]
ResolvedBackend = Literal["numpy", "torch"]
ENV_VAR_BACKEND = "PRISM_RV_BACKEND"


def is_torch_available() -> bool:
    """Return ``True`` if PyTorch can be imported in this environment."""
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def resolve_backend(backend: BackendName = "auto") -> ResolvedBackend:
    """Resolve ``"auto"``, ``"numpy"``, or ``"torch"`` into a concrete core name.

    When ``backend="auto"``, checks the ``PRISM_RV_BACKEND`` environment variable
    (``"numpy"`` or ``"torch"``) and defaults to ``"numpy"`` if unset.
    """
    choice = str(backend).strip().lower()
    if choice == "auto":
        env_choice = os.environ.get(ENV_VAR_BACKEND, "").strip().lower()
        choice = env_choice if env_choice in ("numpy", "torch") else "numpy"

    if choice == "numpy":
        return "numpy"
    if choice == "torch":
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "backend='torch' requested, but PyTorch is not installed. "
                "Install PyTorch (`pip install torch`) or use backend='numpy'."
            ) from exc
        return "torch"
    raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'torch'.")


def create_extractor(
    grid: LogLambdaGridSpec,
    template_init: np.ndarray,
    *,
    backend: BackendName = "auto",
    device: Any = None,
    num_orders: int = 15,
    poly_degree: int = 2,
    edge_trim: int = 128,
    use_teff_conditioning: bool = False,
    snr_gate_ref: float = 0.0,
    adaptive_depth_bins: bool = True,
    gn_iters: int = 2,
    fft_workers: int = 1,
) -> Any:
    """Instantiate a physics feature extractor on the requested compute core."""
    resolved = resolve_backend(backend)
    if resolved == "numpy":
        return PhysicsInvariantExtractorNP(
            grid,
            np.asarray(template_init, dtype=np.float32),
            num_orders=num_orders,
            poly_degree=poly_degree,
            edge_trim=edge_trim,
            use_teff_conditioning=use_teff_conditioning,
            snr_gate_ref=snr_gate_ref,
            adaptive_depth_bins=adaptive_depth_bins,
            gn_iters=gn_iters,
            fft_workers=fft_workers,
        )

    import torch
    from prism_rv.model import PhysicsInvariantRVModel

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    tpl_t = (
        template_init.detach().clone()
        if isinstance(template_init, torch.Tensor)
        else torch.from_numpy(np.asarray(template_init, dtype=np.float32))
    )
    return PhysicsInvariantRVModel(
        grid,
        tpl_t,
        num_orders=num_orders,
        poly_degree=poly_degree,
        edge_trim=edge_trim,
        hidden_dim=0,
        use_teff_conditioning=use_teff_conditioning,
        snr_gate_ref=snr_gate_ref,
        adaptive_depth_bins=adaptive_depth_bins,
        gn_iters=gn_iters,
    ).to(dev).eval()


@dataclass
class PRISMRVEngine:
    """Backend-agnostic handle for running zero-shot PRISM-RV predictions."""

    backend: ResolvedBackend
    model: Any
    f_scale: Any
    clean_idx: tuple[int, ...]
    is_visnir: bool = False
    device: Any = None
    n_workers: int = -1

    def predict_star(
        self,
        grid: LogLambdaGridSpec,
        flux: np.ndarray,
        sig: np.ndarray,
        dq: np.ndarray,
        ec: np.ndarray,
        tpl: np.ndarray,
        *,
        poly_degree: int = 2,
        gn_iters: int = 2,
        edge_trim: int = 128,
        adaptive_depth_bins: bool = True,
        clean_idx: tuple[int, ...] | None = None,
        cahk_s_index: np.ndarray | None = None,
        cahk_snr: np.ndarray | None = None,
        cahk_snr_ref: float = 50.0,
        cahk_snr_slope: float = 6.0,
        bjd: np.ndarray | None = None,
        fiber_upgrade_bjd: float | None = 2457170.0,
        min_fiber_segment_epochs: int = 8,
        halpha_index: np.ndarray | None = None,
        caii_irt_index: np.ndarray | None = None,
        rv_drift_m_s: np.ndarray | None = None,
        eb_gain_tau: float | None = None,
        n_workers: int | None = None,
    ) -> np.ndarray:
        """Predict zero-shot radial velocities (m/s) for one star on the active core."""
        n_orders = int(flux.shape[1])
        c_idx = self.clean_idx if clean_idx is None else tuple(int(i) for i in clean_idx)
        tpl_arr = np.asarray(tpl, dtype=np.float32)
        if tpl_arr.ndim == 3 and tpl_arr.shape[0] == 1:
            tpl_2d = tpl_arr[0]
        else:
            tpl_2d = tpl_arr

        if self.backend == "numpy":
            ext = PhysicsInvariantExtractorNP(
                grid,
                tpl_2d,
                num_orders=n_orders,
                poly_degree=poly_degree,
                edge_trim=edge_trim,
                adaptive_depth_bins=adaptive_depth_bins,
                gn_iters=gn_iters,
                fft_workers=1,
            )
            workers = self.n_workers if n_workers is None else int(n_workers)
            if self.is_visnir:
                return self.model.predict_star(
                    ext,
                    self.f_scale,
                    flux,
                    sig,
                    dq,
                    ec,
                    tpl_2d,
                    clean_idx=c_idx,
                    halpha_index=halpha_index,
                    caii_irt_index=caii_irt_index,
                    rv_drift_m_s=rv_drift_m_s,
                    eb_gain_tau=eb_gain_tau,
                    n_workers=workers,
                )
            return self.model.predict_star(
                ext,
                self.f_scale,
                flux,
                sig,
                dq,
                ec,
                tpl_2d,
                clean_idx=c_idx,
                cahk_s_index=cahk_s_index,
                cahk_snr=cahk_snr,
                cahk_snr_ref=cahk_snr_ref,
                cahk_snr_slope=cahk_snr_slope,
                bjd=bjd,
                fiber_upgrade_bjd=fiber_upgrade_bjd,
                min_fiber_segment_epochs=min_fiber_segment_epochs,
                eb_gain_tau=eb_gain_tau,
                n_workers=workers,
            )

        import torch
        from prism_rv.model import PhysicsInvariantRVModel

        dev = self.device if self.device is not None else torch.device("cpu")
        tpl_t = torch.from_numpy(tpl_2d).to(dev)
        ext_pt = PhysicsInvariantRVModel(
            grid,
            tpl_t,
            num_orders=n_orders,
            poly_degree=poly_degree,
            edge_trim=edge_trim,
            hidden_dim=0,
            adaptive_depth_bins=adaptive_depth_bins,
            gn_iters=gn_iters,
        ).to(dev).eval()
        if self.is_visnir:
            return self.model.predict_star(
                ext_pt,
                self.f_scale,
                flux,
                sig,
                dq,
                ec,
                tpl_t.unsqueeze(0),
                dev,
                clean_idx=c_idx,
                halpha_index=halpha_index,
                caii_irt_index=caii_irt_index,
                rv_drift_m_s=rv_drift_m_s,
                eb_gain_tau=eb_gain_tau,
            )
        return self.model.predict_star(
            ext_pt,
            self.f_scale,
            flux,
            sig,
            dq,
            ec,
            tpl_t.unsqueeze(0),
            dev,
            clean_idx=c_idx,
            cahk_s_index=cahk_s_index,
            cahk_snr=cahk_snr,
            cahk_snr_ref=cahk_snr_ref,
            cahk_snr_slope=cahk_snr_slope,
            bjd=bjd,
            fiber_upgrade_bjd=fiber_upgrade_bjd,
            min_fiber_segment_epochs=min_fiber_segment_epochs,
            eb_gain_tau=eb_gain_tau,
        )


def export_checkpoint_to_json(pt_path: Path | str, json_path: Path | str | None = None) -> Path:
    """Convert a PyTorch ``.pt`` PRISM-RV checkpoint into a portable ``.json`` checkpoint."""
    import torch

    src = Path(pt_path)
    dst = Path(json_path) if json_path is not None else src.with_suffix(".json")
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    moe_state = ckpt["moe"]
    f_scale = ckpt["f_scale"].detach().cpu().numpy()
    clean_idx = tuple(int(i) for i in ckpt.get("clean_idx", V9_MOE_CLEAN_IDX))
    is_visnir = "cool_centers" in moe_state or str(ckpt.get("instrument", "")).upper().startswith("CARMENES")

    if is_visnir:
        model = PRISMRVVisNIRModelNP.from_torch_state_dict(moe_state)
        payload = model.to_dict(f_scale=f_scale, clean_idx=clean_idx)
    else:
        model_opt = BoundedMoELinearRVNP.from_torch_state_dict(moe_state)
        payload = model_opt.to_dict(f_scale=f_scale, clean_idx=clean_idx)
        payload["uses_cahk"] = bool(ckpt.get("uses_cahk", model_opt.n_features > len(clean_idx)))

    dst.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dst


def load_prism_rv_checkpoint(
    path: Path | str,
    *,
    backend: BackendName = "auto",
    device: Any = None,
    n_workers: int = -1,
) -> PRISMRVEngine:
    """Load a PRISM-RV checkpoint (``.json`` or ``.pt``) onto the selected compute core.

    If ``backend="numpy"`` (or ``"auto"`` -> ``"numpy"``) and a ``.pt`` path is passed
    whose sibling ``.json`` file exists, the ``.json`` file is loaded directly without
    importing PyTorch.
    """
    resolved = resolve_backend(backend)
    p = Path(path)

    if resolved == "numpy":
        if p.suffix.lower() != ".json":
            sibling_json = p.with_suffix(".json")
            if sibling_json.exists():
                p = sibling_json

        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            is_visnir = (
                data.get("model_type") == "PRISMRVVisNIRModelNP"
                or "cool_centers" in data
                or str(data.get("instrument", "")).upper().startswith("CARMENES")
            )
            if is_visnir:
                model_np, f_scale, clean_idx = PRISMRVVisNIRModelNP.from_dict(data)
            else:
                model_np, f_scale, clean_idx = BoundedMoELinearRVNP.from_dict(data)
            assert f_scale is not None, f"Checkpoint {p} is missing 'f_scale'"
            return PRISMRVEngine(
                backend="numpy",
                model=model_np,
                f_scale=f_scale,
                clean_idx=clean_idx,
                is_visnir=is_visnir,
                n_workers=n_workers,
            )

        # Fallback: load .pt checkpoint using torch, then convert into pure NumPy model
        import torch

        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        moe_state = ckpt["moe"]
        f_scale = ckpt["f_scale"].detach().cpu().numpy().astype(np.float64)
        clean_idx = tuple(int(i) for i in ckpt.get("clean_idx", V9_MOE_CLEAN_IDX))
        is_visnir = "cool_centers" in moe_state or str(ckpt.get("instrument", "")).upper().startswith("CARMENES")
        model_np = (
            PRISMRVVisNIRModelNP.from_torch_state_dict(moe_state)
            if is_visnir
            else BoundedMoELinearRVNP.from_torch_state_dict(moe_state)
        )
        return PRISMRVEngine(
            backend="numpy",
            model=model_np,
            f_scale=f_scale,
            clean_idx=clean_idx,
            is_visnir=is_visnir,
            n_workers=n_workers,
        )

    # PyTorch backend
    import torch
    from prism_rv.model import BoundedMoELinearRV
    from prism_rv.visnir_model import PRISMRVVisNIRModel

    dev = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        is_visnir = (
            data.get("model_type") == "PRISMRVVisNIRModelNP"
            or "cool_centers" in data
            or str(data.get("instrument", "")).upper().startswith("CARMENES")
        )
        w_np = np.asarray(data["expert_weights"], dtype=np.float32)
        f_scale_t = torch.tensor(data["f_scale"], dtype=torch.float32, device=dev)
        clean_idx = tuple(int(i) for i in data.get("clean_idx", V9_MOE_CLEAN_IDX))
        if is_visnir:
            model_pt = PRISMRVVisNIRModel(n_features=int(w_np.shape[1]), n_experts=int(w_np.shape[0])).to(dev)
            state = {
                "expert_weights": torch.from_numpy(w_np),
                "bias": torch.tensor(data["bias"], dtype=torch.float32).reshape(1),
                "snr_slope_raw": torch.tensor(float(data["snr_slope_raw"]), dtype=torch.float32),
                "snr_shift": torch.tensor(float(data["snr_shift"]), dtype=torch.float32),
                "cool_centers": torch.tensor(data.get("cool_centers", [-1.0, 0.0, 1.0]), dtype=torch.float32),
            }
        else:
            model_pt = BoundedMoELinearRV(n_features=int(w_np.shape[1]), n_experts=int(w_np.shape[0])).to(dev)
            state = {
                "expert_weights": torch.from_numpy(w_np),
                "bias": torch.tensor(data["bias"], dtype=torch.float32).reshape(1),
                "snr_slope_raw": torch.tensor(float(data["snr_slope_raw"]), dtype=torch.float32),
                "snr_shift": torch.tensor(float(data["snr_shift"]), dtype=torch.float32),
                "teff_centers": torch.tensor(data.get("teff_centers", [-1.0, 0.0, 1.0]), dtype=torch.float32),
            }
        model_pt.load_state_dict(state, strict=True)
        model_pt.eval()
        return PRISMRVEngine(
            backend="torch",
            model=model_pt,
            f_scale=f_scale_t,
            clean_idx=clean_idx,
            is_visnir=is_visnir,
            device=dev,
        )

    ckpt = torch.load(p, map_location="cpu", weights_only=True)
    moe_state = ckpt["moe"]
    f_scale_t = ckpt["f_scale"].to(device=dev, dtype=torch.float32)
    clean_idx = tuple(int(i) for i in ckpt.get("clean_idx", V9_MOE_CLEAN_IDX))
    is_visnir = "cool_centers" in moe_state or str(ckpt.get("instrument", "")).upper().startswith("CARMENES")
    n_features = int(f_scale_t.shape[-1])
    n_experts = int(moe_state["expert_weights"].shape[0])
    if is_visnir:
        model_pt = PRISMRVVisNIRModel(n_features=n_features, n_experts=n_experts).to(dev)
    else:
        model_pt = BoundedMoELinearRV(n_features=n_features, n_experts=n_experts).to(dev)
    model_pt.load_state_dict(moe_state, strict=True)
    model_pt.eval()
    return PRISMRVEngine(
        backend="torch",
        model=model_pt,
        f_scale=f_scale_t,
        clean_idx=clean_idx,
        is_visnir=is_visnir,
        device=dev,
    )
