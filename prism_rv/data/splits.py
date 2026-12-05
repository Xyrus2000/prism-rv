"""Gate 1: Rotation-cycle / season-disjoint temporal splitting with anti-leakage verification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from prism_rv.contracts import DatasetContract


@dataclass(frozen=True)
class TemporalSplitIndices:
    """Chronological train/val/test epoch indices with verified buffer gaps."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    dropped_buffer: np.ndarray
    min_gap_days: float


def make_time_disjoint_splits(
    bjd: np.ndarray,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    min_split_gap_days: float = 30.0,
) -> TemporalSplitIndices:
    """Partition epochs chronologically into train/val/test with quarantine buffers.

    Any epoch within ``min_split_gap_days`` of a split boundary is placed in
    ``dropped_buffer`` so stellar rotation (~25-27 d) cannot leak across splits.
    """
    bjd64 = np.asarray(bjd, dtype=np.float64).reshape(-1)
    if bjd64.size < 9:
        raise ValueError(f"need at least 9 epochs to form train/val/test splits, got {bjd64.size}")
    if not np.all(np.isfinite(bjd64)):
        raise ValueError("bjd contains non-finite timestamps")
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("invalid train_frac / val_frac")

    order = np.argsort(bjd64, kind="mergesort")
    t_sorted = bjd64[order]
    n = int(t_sorted.size)
    total_span = float(t_sorted[-1] - t_sorted[0])
    if total_span <= 2.0 * min_split_gap_days:
        raise ValueError(
            f"time baseline ({total_span:.1f} d) is too short for two "
            f"{min_split_gap_days:.1f} d quarantine gaps"
        )

    # Split by epoch count (robust to multi-month seasonal observing gaps) while
    # enforcing strict >= min_split_gap_days quarantine buffers at each boundary.
    n_train = max(3, int(round(n * train_frac)))
    n_val = max(3, int(round(n * val_frac)))

    # Ensure enough epochs remain for val + test after quarantine buffers
    while n_train >= 3:
        t_tr_end = float(t_sorted[n_train - 1])
        val_start = int(np.searchsorted(t_sorted, t_tr_end + min_split_gap_days, side="left"))
        val_end = min(val_start + n_val, n)
        if val_end > val_start:
            t_va_end = float(t_sorted[val_end - 1])
            test_start = int(np.searchsorted(t_sorted, t_va_end + min_split_gap_days, side="left"))
            if test_start < n:
                break
        n_train -= 1
    else:
        raise ValueError(
            f"unable to form non-empty train/val/test splits with {min_split_gap_days:.1f} d gaps"
        )

    train_idx = order[:n_train]
    val_idx = order[val_start:val_end]
    test_idx = order[test_start:]
    buf_mask = np.ones(n, dtype=bool)
    buf_mask[:n_train] = False
    buf_mask[val_start:val_end] = False
    buf_mask[test_start:] = False
    buf_idx = order[buf_mask]

    contract = DatasetContract(min_split_gap_days=min_split_gap_days)
    min_gap = contract.validate_time_splits(bjd64[train_idx], bjd64[val_idx], bjd64[test_idx])

    return TemporalSplitIndices(
        train=train_idx,
        val=val_idx,
        test=test_idx,
        dropped_buffer=buf_idx,
        min_gap_days=min_gap,
    )
