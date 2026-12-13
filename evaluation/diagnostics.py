"""Width-stratified RGB miss rates and local error–width correlations."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import pearsonr, rankdata
import torch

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


def im2im_quartiles(sizes, losses):
    """Adapted from im2im-uq get_rcps_metrics_from_outputs (MIT, see IM2IM_LICENSE.txt)."""
    sizes = torch.tensor(sizes, dtype=torch.float32)
    sizes += torch.rand(sizes.shape, generator=torch.Generator().manual_seed(777)) * 1e-6
    cutoffs = torch.quantile(sizes, torch.tensor([0.25, 0.5, 0.75]))
    bins = torch.cat((torch.zeros(1), cutoffs))
    buckets = torch.bucketize(sizes, bins) - 1
    losses = torch.tensor(losses, dtype=torch.float64)
    rates = []
    for bucket in range(4):
        group = losses[buckets == bucket]
        rates.append(dict(images=group.numel(), mean_image_miss_rate=group.mean().item() if group.numel() else None))
    return dict(width_cutoffs=cutoffs.tolist(), quartiles=rates, excluded_images=int((buckets < 0).sum()))


def summarize(images, *, absolute_width=False):
    """Consume (prediction, target, lower, upper) CHW images, in split order."""
    sampler = np.random.RandomState(777)
    sampled_widths, image_losses = [], []
    patch_means = []
    valid_patches = 0
    with TemporaryDirectory() as folder:
        width_path = Path(folder) / "widths.bin"
        missed_path = Path(folder) / "missed-widths.bin"
        with width_path.open("wb") as all_file, missed_path.open("wb") as missed_file:
            for pred, target, lo, hi in images:
                error, width = error_and_width(pred, target, lo, hi, absolute_width=absolute_width)
                patches = patch_correlations(gaussian_blur(error, 2), gaussian_blur(width, 2))
                valid = np.isfinite(patches).all(axis=1)
                valid_patches += int(valid.sum())
                patch_means.append(patches[valid].mean(axis=0) if valid.any() else None)
                signed_width = hi - lo
                outside = (target < lo) | (target > hi)
                sampled_widths.append(signed_width.flat[sampler.choice(signed_width.size)])
                image_losses.append(outside.mean())
                lengths = np.maximum(signed_width, 0).astype(np.float32)
                lengths.tofile(all_file)
                lengths[outside].tofile(missed_file)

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
    return dict(im2im_reference=im2im_quartiles(sampled_widths, image_losses),
                patch_sigma_pixels=2, images=len(patch_means), width_cutoffs=cutoffs.tolist(),
                quartiles=[dict(count=int(n), misses=int(k), miss_rate=float(k/n) if n else None)
                           for n,k in zip(totals, misses)],
                patch_pearson=correlations[0], patch_spearman=correlations[1],
                valid_patches=valid_patches, valid_images=len(means))
