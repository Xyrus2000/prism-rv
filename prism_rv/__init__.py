"""PRISM-RV: Physics-guided Radial-velocity Invariant Spectral Model."""

from __future__ import annotations

from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.contracts import (
    DatasetContract,
    HARPS,
    HARPS_N_SOLAR,
    InstrumentSpec,
    LogLambdaGridSpec,
)
from prism_rv.forward_model import fourier_doppler_shift_1d
from prism_rv.model import (
    BoundedMoELinearRV,
    PRISMRVModel,
    PhysicsInvariantRVModel,
    V9_MOE_CLEAN_IDX,
    compute_relative_cahk,
)
from prism_rv.vetting import (
    chromatic_consistency,
    fit_stage2_models,
    nightly_bin_rv,
    qp_gp_kernel,
    split_half_phase_coherence,
)

__all__ = [
    "BoundedMoELinearRV",
    "DatasetContract",
    "HARPS",
    "HARPS_N_SOLAR",
    "InstrumentSpec",
    "LogLambdaGridSpec",
    "PRISMRVModel",
    "PhysicsInvariantRVModel",
    "TemplateMatchingBaseline",
    "V9_MOE_CLEAN_IDX",
    "chromatic_consistency",
    "compute_relative_cahk",
    "fit_stage2_models",
    "fourier_doppler_shift_1d",
    "nightly_bin_rv",
    "qp_gp_kernel",
    "split_half_phase_coherence",
]
