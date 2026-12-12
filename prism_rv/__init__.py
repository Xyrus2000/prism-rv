"""PRISM-RV: Physics-guided Radial-velocity Invariant Spectral Model.

Supports two selectable compute cores via :mod:`prism_rv.backend`:
  - ``"numpy"`` (default): Pure NumPy/SciPy core with zero PyTorch dependency.
  - ``"torch"``: PyTorch core with CUDA GPU and autograd support.

PyTorch-dependent symbols (e.g. :class:`BoundedMoELinearRV`,
:class:`PhysicsInvariantRVModel`, :class:`TemplateMatchingBaseline`) are loaded
lazily on first attribute access so importing ``prism_rv`` with the NumPy/SciPy
core never pays PyTorch startup overhead.
"""

from __future__ import annotations

import importlib
from typing import Any

from prism_rv.backend import (
    BackendName,
    PRISMRVEngine,
    create_extractor,
    export_checkpoint_to_json,
    is_torch_available,
    load_prism_rv_checkpoint,
    resolve_backend,
)
from prism_rv.contracts import (
    CARMENES_NIR,
    CARMENES_VIS,
    CORALIE,
    DatasetContract,
    ELODIE,
    ESPRESSO,
    EXPRES,
    HARPS,
    HARPS_N_SOLAR,
    InstrumentSpec,
    LogLambdaGridSpec,
    NEID,
    SOPHIE_HE,
    SOPHIE_HR,
)
from prism_rv.numpy_engine import (
    BoundedMoELinearRVNP,
    PRISMRVVisNIRModelNP,
    PhysicsInvariantExtractorNP,
    V9_MOE_CLEAN_IDX,
    VISNIR_FEATURE_NAMES,
    compute_cahk_snr_gate,
    compute_relative_cahk,
    compute_relative_index,
    compute_template_np,
    fit_empirical_bayes_gain,
    fourier_doppler_shift_1d_np,
)
from prism_rv.vetting import (
    chromatic_consistency,
    fit_multi_output_gp,
    fit_stage2_models,
    nightly_bin_rv,
    qp_gp_kernel,
    qp_gp_kernel_and_derivatives,
    split_half_phase_coherence,
)

# Lazy-loaded PyTorch-backed exports (imported only when accessed)
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "TemplateMatchingBaseline": ("prism_rv.baselines", "TemplateMatchingBaseline"),
    "fourier_doppler_shift_1d": ("prism_rv.forward_model", "fourier_doppler_shift_1d"),
    "MultiSpectrographResult": ("prism_rv.fusion", "MultiSpectrographResult"),
    "SpectrographDataset": ("prism_rv.fusion", "SpectrographDataset"),
    "fuse_multi_spectrograph_star": ("prism_rv.fusion", "fuse_multi_spectrograph_star"),
    "multi_instrument_gls": ("prism_rv.fusion", "multi_instrument_gls"),
    "BoundedMoELinearRV": ("prism_rv.model", "BoundedMoELinearRV"),
    "PRISMRVModel": ("prism_rv.model", "PRISMRVModel"),
    "PhysicsInvariantRVModel": ("prism_rv.model", "PhysicsInvariantRVModel"),
    "PRISMRVVisNIRModel": ("prism_rv.visnir_model", "PRISMRVVisNIRModel"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'prism_rv' has no attribute {name!r}")


__all__ = [
    "BackendName",
    "BoundedMoELinearRV",
    "BoundedMoELinearRVNP",
    "CARMENES_NIR",
    "CARMENES_VIS",
    "CORALIE",
    "DatasetContract",
    "ELODIE",
    "ESPRESSO",
    "EXPRES",
    "HARPS",
    "HARPS_N_SOLAR",
    "InstrumentSpec",
    "LogLambdaGridSpec",
    "MultiSpectrographResult",
    "NEID",
    "PRISMRVEngine",
    "PRISMRVModel",
    "PRISMRVVisNIRModel",
    "PRISMRVVisNIRModelNP",
    "PhysicsInvariantExtractorNP",
    "PhysicsInvariantRVModel",
    "SOPHIE_HE",
    "SOPHIE_HR",
    "SpectrographDataset",
    "TemplateMatchingBaseline",
    "V9_MOE_CLEAN_IDX",
    "VISNIR_FEATURE_NAMES",
    "chromatic_consistency",
    "compute_cahk_snr_gate",
    "compute_relative_cahk",
    "compute_relative_index",
    "compute_template_np",
    "create_extractor",
    "export_checkpoint_to_json",
    "fit_empirical_bayes_gain",
    "fit_multi_output_gp",
    "fit_stage2_models",
    "fourier_doppler_shift_1d",
    "fourier_doppler_shift_1d_np",
    "fuse_multi_spectrograph_star",
    "is_torch_available",
    "load_prism_rv_checkpoint",
    "multi_instrument_gls",
    "nightly_bin_rv",
    "qp_gp_kernel",
    "qp_gp_kernel_and_derivatives",
    "resolve_backend",
    "split_half_phase_coherence",
]
