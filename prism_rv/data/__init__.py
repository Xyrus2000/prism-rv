"""Data ingestion, memmap streaming, and time-disjoint splitting for PRISM-RV."""

from __future__ import annotations

from prism_rv.data.carmenes import (
    CARMENES_NIR_CLEAN_ORDERS,
    CARMENES_VIS_CLEAN_ORDERS,
    GAVO_TAP_SYNC_URL,
    accref_to_static_fits_url,
    download_carmenes_fits,
    load_carmenes_fits,
    query_carmenes_objects,
    query_carmenes_spectra,
    select_well_spaced_carmenes,
    stage_carmenes_star,
)
from prism_rv.data.eso_harps import (
    CohortTarget,
    DEFAULT_MIXED_COHORT,
    ESO_TAP_SYNC_URL,
    download_eso_dp_id,
    query_eso_harps_spectra,
    select_well_spaced_epochs,
    stage_eso_harps_star,
)
from prism_rv.data.gaia_dr4 import (
    GAIA_TAP_SYNC_URL,
    GaiaDR4Source,
    query_gaia_dr4_nss_flag,
    query_gaia_dr4_source,
    vet_gaia_dr4_astrometry,
)
from prism_rv.data.ohp_spectrographs import (
    convolve_to_instrument_lsf,
    infer_ohp_instrument,
    parse_ohp_s1d_fits,
    stage_ohp_star,
)
from prism_rv.data.splits import TemporalSplitIndices, make_time_disjoint_splits
from prism_rv.data.streaming import RVMemmapStore, write_rv_memmap_split

__all__ = [
    "CARMENES_NIR_CLEAN_ORDERS",
    "CARMENES_VIS_CLEAN_ORDERS",
    "CohortTarget",
    "DEFAULT_MIXED_COHORT",
    "ESO_TAP_SYNC_URL",
    "GAIA_TAP_SYNC_URL",
    "GAVO_TAP_SYNC_URL",
    "GaiaDR4Source",
    "RVMemmapStore",
    "TemporalSplitIndices",
    "accref_to_static_fits_url",
    "convolve_to_instrument_lsf",
    "download_carmenes_fits",
    "download_eso_dp_id",
    "infer_ohp_instrument",
    "load_carmenes_fits",
    "make_time_disjoint_splits",
    "parse_ohp_s1d_fits",
    "query_carmenes_objects",
    "query_carmenes_spectra",
    "query_eso_harps_spectra",
    "query_gaia_dr4_nss_flag",
    "query_gaia_dr4_source",
    "select_well_spaced_carmenes",
    "select_well_spaced_epochs",
    "stage_carmenes_star",
    "stage_eso_harps_star",
    "stage_ohp_star",
    "vet_gaia_dr4_astrometry",
    "write_rv_memmap_split",
]
