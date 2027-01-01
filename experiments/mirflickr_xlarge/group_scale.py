"""Groupwise multiplicative calibration around Im2im's native interval midpoint."""
import math
import torch


def center_radius(first, second):
    return (first + second) / 2, (second - first).abs() / 2


def bounds(center, radius, multiplier):
    half = radius * multiplier
    return (center - half).clamp(0, 1), (center + half).clamp(0, 1)


def score(target, center, radius):
    """Minimum multiplier for a clipped interval to include an in-range RGB value."""
    residual = (target - center).abs()
    covered_at_zero = target == center.clamp(0, 1)
    return torch.where(covered_at_zero, 0., residual / radius)


def profile(target, center, radius, k, alpha):
    """Group fixed positions by midpoint MSE. Fit relative scales on optimization images only."""
    mse = (target - center).square().mean((0, 1))
    cuts = torch.quantile(mse, torch.arange(1, k, device=mse.device) / k).unique() if k > 1 else mse.new_empty(0)
    labels = torch.bucketize(mse, cuts)
    _, groups = torch.unique(labels, sorted=True, return_inverse=True)
    ratios = score(target, center, radius)
    scales = []
    for g in range(int(groups.max()) + 1):
        values = ratios[:, :, groups == g].reshape(-1)
        rank = math.ceil((1 - alpha) * values.numel())
        scales.append(values.kthvalue(rank).values)
    relative = torch.stack(scales)
    if not torch.isfinite(relative).all():
        raise ValueError('No finite scale reaches the optimization quantile in a group.')
    return groups, relative


def miss_rate(data, scale_map):
    """Use exact integer miss counts across channels and pixels of held-out images."""
    targets, centers, radii = data
    misses = torch.zeros((), device=targets.device, dtype=torch.int64)
    for target, center, radius in zip(targets.split(80), centers.split(80), radii.split(80)):
        lo, hi = bounds(center, radius, scale_map)
        misses += ((target < lo) | (target > hi)).sum()
    return misses.item() / targets.numel()


def certify(data, relative_map, max_risk):
    """Find the smallest common factor passing the original HB threshold, to 1e-6."""
    low, high = 0., 1.
    if miss_rate(data, relative_map * low) <= max_risk:
        return low, miss_rate(data, relative_map * low)
    risk = miss_rate(data, relative_map)
    while risk > max_risk:
        low, high = high, 2 * high
        if not math.isfinite(high) or not torch.isfinite(relative_map * high).all():
            raise ValueError('Could not bracket a passing scale.')
        risk = miss_rate(data, relative_map * high)
    while high - low > 1e-6:
        mid = (low + high) / 2
        rate = miss_rate(data, relative_map * mid)
        if rate <= max_risk:
            high, risk = mid, rate
        else:
            low = mid
    return high, risk
