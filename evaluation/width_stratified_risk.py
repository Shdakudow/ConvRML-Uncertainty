"""RGB miss rates grouped by predicted interval width."""
from pathlib import Path

import numpy as np
import torch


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


class WidthStratifiedRisk:
    """Accumulate the sampled Im2im reference and pooled RGB quartiles in a fresh scratch folder."""

    def __init__(self, folder):
        self.sampler = np.random.RandomState(777)
        self.sampled_widths = []
        self.image_losses = []
        self.width_path = Path(folder) / "widths.bin"
        self.missed_path = Path(folder) / "missed-widths.bin"
        self.width_path.touch(exist_ok=False)
        self.missed_path.touch(exist_ok=False)

    def update(self, target, lower, upper):
        signed_width = upper - lower
        outside = (target < lower) | (target > upper)
        self.sampled_widths.append(signed_width.flat[self.sampler.choice(signed_width.size)])
        self.image_losses.append(outside.mean())
        lengths = np.maximum(signed_width, 0).astype(np.float32)
        with self.width_path.open("ab") as widths, self.missed_path.open("ab") as missed:
            lengths.tofile(widths)
            lengths[outside].tofile(missed)

    def result(self):
        if not self.image_losses:
            raise ValueError("No images supplied")
        # Sort once per population. Cutoffs are pooled over all test images.
        widths = np.memmap(self.width_path, dtype=np.float32, mode="r+")
        widths.sort()
        cutoffs = np.quantile(widths, [0.25, 0.5, 0.75], method="linear")
        def counts(values):
            stops = np.searchsorted(values, cutoffs, side="right")
            return np.diff(np.r_[0, stops, len(values)])
        totals = counts(widths)
        misses = np.zeros(4, dtype=np.int64)
        if self.missed_path.stat().st_size:
            missed = np.memmap(self.missed_path, dtype=np.float32, mode="r+")
            missed.sort()
            misses = counts(missed)
            del missed
        del widths
        return dict(im2im_reference=im2im_quartiles(self.sampled_widths, self.image_losses),
                    images=len(self.image_losses), width_cutoffs=cutoffs.tolist(),
                    quartiles=[dict(count=int(n), misses=int(k), miss_rate=float(k/n) if n else None)
                               for n, k in zip(totals, misses)])
