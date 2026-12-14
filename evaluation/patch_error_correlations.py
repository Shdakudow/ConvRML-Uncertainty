"""Local Pearson and Spearman correlation of reconstruction error with interval width."""
import numpy as np
from scipy.stats import pearsonr, rankdata

from evaluation.maps import error_and_width, gaussian_blur


def patch_correlations(error, width):
    """Return Pearson and tie-aware Spearman in each tile of a 10 by 10 grid."""
    if error.shape != width.shape or error.ndim != 2 or min(error.shape) < 10:
        raise ValueError("Expected matching spatial maps of at least 10 by 10 pixels")
    # Group equal-size patches for vectorized ranking, including uneven border tiles.
    groups = {}
    for row, (e, w) in enumerate(zip(np.array_split(error, 10), np.array_split(width, 10))):
        for col, (a, b) in enumerate(zip(np.array_split(e, 10, axis=1), np.array_split(w, 10, axis=1))):
            groups.setdefault(a.size, []).append((10 * row + col, a.ravel(), b.ravel()))

    scores = np.full((100, 2), np.nan)
    for patches in groups.values():
        indices, a, b = zip(*patches)
        a, b = np.stack(a), np.stack(b)
        valid = (np.ptp(a, axis=1) > 0) & (np.ptp(b, axis=1) > 0)
        if valid.any():
            rows = np.asarray(indices)[valid]
            a, b = a[valid], b[valid]
            scores[rows, 0] = pearsonr(a, b, axis=1).statistic
            scores[rows, 1] = pearsonr(rankdata(a, axis=1), rankdata(b, axis=1), axis=1).statistic
    return scores


class PatchErrorCorrelations:
    """Average valid patches within each image, then weight images equally."""

    def __init__(self):
        self.image_means = []
        self.valid_patches = 0

    def update(self, prediction, target, lower, upper, *, absolute_width=False):
        error, width = error_and_width(prediction, target, lower, upper, absolute_width=absolute_width)
        patches = patch_correlations(gaussian_blur(error, 2), gaussian_blur(width, 2))
        valid = np.isfinite(patches).all(axis=1)
        if valid.any():
            self.valid_patches += int(valid.sum())
            self.image_means.append(patches[valid].mean(axis=0))

    def result(self):
        means = np.mean(self.image_means, axis=0) if self.image_means else (None, None)
        return dict(patch_sigma_pixels=2, patch_pearson=means[0], patch_spearman=means[1],
                    valid_patches=self.valid_patches, valid_images=len(self.image_means))
