"""Data ingestion, memmap streaming, and time-disjoint splitting for PRISM-RV."""

from __future__ import annotations

from prism_rv.data.eso_harps import (
    CohortTarget,
    DEFAULT_MIXED_COHORT,
    ESO_TAP_SYNC_URL,
    download_eso_dp_id,
    query_eso_harps_spectra,
    select_well_spaced_epochs,
    stage_eso_harps_star,
)
from prism_rv.data.splits import TemporalSplitIndices, make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore, write_rv_memmap_split

__all__ = [
    "CohortTarget",
    "DEFAULT_MIXED_COHORT",
    "ESO_TAP_SYNC_URL",
    "RVMemmapStore",
    "TemporalSplitIndices",
    "download_eso_dp_id",
    "make_time_disjoint_splits",
    "query_eso_harps_spectra",
    "select_well_spaced_epochs",
    "stage_eso_harps_star",
    "write_rv_memmap_split",
]
