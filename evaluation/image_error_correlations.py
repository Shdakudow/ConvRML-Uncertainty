"""Whole-image Pearson and Spearman correlations between absolute error and interval width."""

import numpy as np
from scipy.stats import pearsonr, spearmanr

from evaluation.maps import flatten_spatial_maps


def correlations(error, width):
    """Pixelwise Pearson and Spearman for one image; constant maps give NaN."""
    error, width = flatten_spatial_maps(error, width)
    if np.ptp(error) == 0 or np.ptp(width) == 0:
        return {"pearson": np.nan, "spearman": np.nan}
    return {
        "pearson": float(pearsonr(error, width).statistic),
        "spearman": float(spearmanr(error, width).statistic),
    }
