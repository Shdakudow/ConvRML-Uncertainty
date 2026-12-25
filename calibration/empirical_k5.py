"""Empirical five-group Im2im fit for the MIRFLICKR Tiny/Small comparison.

This estimates coverage on held-out images. It does not apply an HB certificate.
"""
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset


def group_scales(target, center, radius):
    """Group pixels by midpoint MSE and estimate the 90th percentile in each group."""
    mse = (target - center).square().mean((0, 1))
    cuts = torch.quantile(mse, torch.arange(1, 5) / 5)
    groups = torch.bucketize(mse, cuts)
    residual = (target - center).abs()
    ratios = torch.where(target == center.clamp(0, 1), 0., residual / radius)
    scales = []
    for group in range(5):
        values = ratios[:, :, groups == group].flatten()
        if not values.numel():
            raise ValueError("Tied cutoffs left an empty MIRFLICKR calibration group")
        scales.append(values.kthvalue(math.ceil(.9 * values.numel())).values)
    scales = torch.stack(scales)
    if not torch.isfinite(scales).all():
        raise ValueError("A calibration group requires an infinite scale")
    return groups, scales


def bounds(center, radius, scale):
    half_width = radius * scale
    return (center - half_width).clamp(0, 1), (center + half_width).clamp(0, 1)


def fit_factor(data, scale_map):
    """Bisect the common multiplier to 1e-6 using held-out RGB coverage."""
    def coverage(factor):
        count = 0
        for target, center, radius in zip(*(buffer.split(80) for buffer in data)):
            lo, hi = bounds(center, radius, scale_map * factor)
            count += int(((lo <= target) & (target <= hi)).sum())
        return count / data[0].numel()

    low, high = 0., 1.
    if coverage(low) >= .9:
        return low, coverage(low)
    while coverage(high) < .9:
        low, high = high, 2 * high
        if not torch.isfinite(scale_map * high).all() or high > torch.finfo(scale_map.dtype).max:
            raise ValueError("The fitted groups cannot reach 90% empirical coverage")
    while high - low > 1e-6:
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        if coverage(mid) >= .9:
            high = mid
        else:
            low = mid
    return high, coverage(high)


class EmpiricalK5:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def fit(self, loader, device):
        # Reuse only image indices from the released split. Refit all five scales.
        path = Path(__file__).resolve().parents[1] / "weights/mirflickr/im2im/calibration.pt"
        split = torch.load(path, map_location="cpu", weights_only=True)["parameters"]
        opt = split["optimization_indices"]
        cal = split["calibration_indices"]
        order = list(opt) + list(cal)
        if sorted(order) != list(range(len(loader.dataset))):
            raise ValueError("Expected the original MIRFLICKR calibration split")
        batches = DataLoader(Subset(loader.dataset, order), batch_size=loader.batch_size,
                             num_workers=loader.num_workers)
        self.model.eval()
        shape = (len(order), *loader.dataset[0][1].shape)
        cache = [torch.empty(shape, device=device) for _ in range(3)]
        offset = 0
        for x, y in batches:
            _, a, b = self.model.bounds(x.to(device))
            for buf, value in zip(cache, (y, (a + b) / 2, (b - a).abs() / 2)):
                buf[offset:offset + len(y)].copy_(value)
            offset += len(y)

        groups, relative = group_scales(*(buf[:len(opt)].cpu() for buf in cache))
        factor, coverage = fit_factor([buf[len(opt):] for buf in cache], relative[groups].to(device))
        scales = factor * relative
        self.parameters = dict(
            procedure="Empirical multiplicative K=5", n_optimization_images=len(opt),
            n_images=len(cal), optimization_indices=opt, calibration_indices=cal,
            target_coverage=.9, calibration_coverage=coverage, factor=factor,
            groups=groups, relative_scales=relative.tolist(), scales=scales.tolist(),
            scale_map=scales[groups],
        )
        return self.parameters

    @torch.inference_mode()
    def predict(self, image):
        reconstruction, a, b = self.model.bounds(image)
        scale = self.parameters["scale_map"].to(image.device)
        return reconstruction, *bounds((a + b) / 2, (b - a).abs() / 2, scale)
