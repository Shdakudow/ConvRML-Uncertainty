"""Area under the sparsification error curve (AUSE) for one image."""

import numpy as np
from scipy.integrate import trapezoid

from evaluation.maps import flatten_spatial_maps


def ause(error, width):
    """Area between uncertainty-ranked and oracle normalized MAE curves (0–99% removed)."""
    error, width = flatten_spatial_maps(error, width)
    full_mae = error.mean(dtype=np.float64)
    if full_mae == 0:
        return 0.0

    # Retain the lowest-uncertainty pixels. Equal widths share their group's
    # average error so ties at the cutoff are independent of pixel order.
    order = np.argsort(width, kind="stable")
    sorted_width = width[order]
    starts = np.r_[0, np.flatnonzero(sorted_width[1:] != sorted_width[:-1]) + 1]
    counts = np.diff(np.r_[starts, error.size])
    group_means = np.add.reduceat(error[order].astype(np.float64), starts) / counts
    ranked_errors = np.repeat(group_means, counts)

    fractions_removed = np.arange(100) / 100
    keep = np.maximum(1, np.rint((1 - fractions_removed) * error.size).astype(int))
    ranked_mae = np.cumsum(ranked_errors)[keep - 1] / keep
    oracle_mae = np.cumsum(np.sort(error), dtype=np.float64)[keep - 1] / keep
    return float(trapezoid((ranked_mae - oracle_mae) / full_mae, fractions_removed))
