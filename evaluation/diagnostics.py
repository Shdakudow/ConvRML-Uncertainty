"""Width-stratified RGB miss rates and local error–width correlations."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import rankdata

from evaluation.maps import error_and_width


def patch_correlations(error, width):
    """Return Pearson and tie-aware Spearman in each tile of a 10 by 10 grid."""
    if error.shape != width.shape or error.ndim != 2 or min(error.shape) < 10:
        raise ValueError("Expected matching spatial maps of at least 10 by 10 pixels")
    # Group equal-size patches for vectorized ranking, including uneven border tiles.
    groups = {}
    for row, (e, w) in enumerate(zip(np.array_split(error, 10), np.array_split(width, 10))):
        for col, (a, b) in enumerate(zip(np.array_split(e, 10, axis=1), np.array_split(w, 10, axis=1))):
            groups.setdefault(a.size, []).append((10 * row + col, a.ravel(), b.ravel()))

    def pearson(a, b):
        a = a - a.mean(axis=1, keepdims=True, dtype=np.float64)
        b = b - b.mean(axis=1, keepdims=True, dtype=np.float64)
        norm = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
        return np.divide((a*b).sum(axis=1), norm, where=norm > 0,
                         out=np.full(len(a), np.nan))

    scores = np.full((100, 2), np.nan)
    for patches in groups.values():
        indices, a, b = zip(*patches)
        a, b = np.stack(a), np.stack(b)
        scores[list(indices), 0] = pearson(a, b)
        scores[list(indices), 1] = pearson(rankdata(a, axis=1), rankdata(b, axis=1))
    return scores


def summarize(images, *, absolute_width=False):
    """Consume (prediction, target, lower, upper) CHW images, in split order."""
    patch_means = []
    valid_patches = 0
    with TemporaryDirectory() as folder:
        width_path = Path(folder) / "widths.bin"
        missed_path = Path(folder) / "missed-widths.bin"
        with width_path.open("wb") as all_file, missed_path.open("wb") as missed_file:
            for pred, target, lo, hi in images:
                error, width = error_and_width(pred, target, lo, hi, absolute_width=absolute_width)
                patches = patch_correlations(error, width)
                valid = np.isfinite(patches).all(axis=1)
                valid_patches += int(valid.sum())
                patch_means.append(patches[valid].mean(axis=0) if valid.any() else None)
                lengths = np.maximum(hi - lo, 0).astype(np.float32)
                lengths.tofile(all_file)
                lengths[(target < lo) | (target > hi)].tofile(missed_file)

        if not patch_means:
            raise ValueError("No images supplied")
        # Sort once per population. Cutoffs are pooled over all test images.
        widths = np.memmap(width_path, dtype=np.float32, mode="r+")
        widths.sort()
        cutoffs = np.quantile(widths, [0.25, 0.5, 0.75], method="linear")
        def counts(values):
            stops = np.searchsorted(values, cutoffs, side="right")
            return np.diff(np.r_[0, stops, len(values)])
        totals = counts(widths)
        misses = np.zeros(4, dtype=np.int64)
        if missed_path.stat().st_size:
            missed = np.memmap(missed_path, dtype=np.float32, mode="r+")
            missed.sort()
            misses = counts(missed)
            del missed
        del widths
    means = [p for p in patch_means if p is not None]
    correlations = np.mean(means, axis=0).tolist() if means else [None, None]
    return dict(images=len(patch_means), width_cutoffs=cutoffs.tolist(),
                quartiles=[dict(count=int(n), misses=int(k), miss_rate=float(k/n) if n else None)
                           for n,k in zip(totals, misses)],
                patch_pearson=correlations[0], patch_spearman=correlations[1],
                valid_patches=valid_patches, valid_images=len(means))
