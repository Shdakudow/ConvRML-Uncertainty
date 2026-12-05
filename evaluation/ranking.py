"""How closely a single image's spatial uncertainty map tracks its absolute error."""

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import pearsonr, spearmanr


def _pixels(error, width):
    error, width = np.asarray(error), np.asarray(width)
    if error.ndim != 2 or error.shape != width.shape or not error.size:
        raise ValueError("Expected matching nonempty 2D error and uncertainty maps")
    if not np.isfinite(error).all() or not np.isfinite(width).all() or np.any(error < 0):
        raise ValueError("Maps must be finite and absolute errors must be nonnegative")
    return error.ravel(), width.ravel()


def correlations(error, width):
    """Pixelwise Pearson and Spearman for one image; constant maps give NaN."""
    error, width = _pixels(error, width)
    if np.ptp(error) == 0 or np.ptp(width) == 0:
        return {"pearson": np.nan, "spearman": np.nan}
    return {
        "pearson": float(pearsonr(error, width).statistic),
        "spearman": float(spearmanr(error, width).statistic),
    }


def ause(error, width):
    """Area between uncertainty-ranked and oracle normalized MAE curves (0–99% removed)."""
    error, width = _pixels(error, width)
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
