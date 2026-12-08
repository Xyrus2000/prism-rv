"""PRISM-RV: Physics-guided Radial-velocity Invariant Spectral Model."""

from __future__ import annotations

from prism_rv.baselines import TemplateMatchingBaseline
from prism_rv.contracts import (
    CORALIE,
    DatasetContract,
    ESPRESSO,
    HARPS,
    HARPS_N_SOLAR,
    InstrumentSpec,
    LogLambdaGridSpec,
)
from prism_rv.forward_model import fourier_doppler_shift_1d
from prism_rv.fusion import (
    MultiSpectrographResult,
    SpectrographDataset,
    fuse_multi_spectrograph_star,
    multi_instrument_gls,
)
from prism_rv.model import (
    BoundedMoELinearRV,
    PRISMRVModel,
    PhysicsInvariantRVModel,
    V9_MOE_CLEAN_IDX,
    compute_cahk_snr_gate,
    compute_relative_cahk,
    fit_empirical_bayes_gain,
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

__all__ = [
    "BoundedMoELinearRV",
    "CORALIE",
    "DatasetContract",
    "ESPRESSO",
    "HARPS",
    "HARPS_N_SOLAR",
    "InstrumentSpec",
    "LogLambdaGridSpec",
    "MultiSpectrographResult",
    "PRISMRVModel",
    "PhysicsInvariantRVModel",
    "SpectrographDataset",
    "TemplateMatchingBaseline",
    "V9_MOE_CLEAN_IDX",
    "chromatic_consistency",
    "compute_cahk_snr_gate",
    "compute_relative_cahk",
    "fit_empirical_bayes_gain",
    "fit_multi_output_gp",
    "fit_stage2_models",
    "fourier_doppler_shift_1d",
    "fuse_multi_spectrograph_star",
    "multi_instrument_gls",
    "nightly_bin_rv",
    "qp_gp_kernel",
    "qp_gp_kernel_and_derivatives",
    "split_half_phase_coherence",
]
