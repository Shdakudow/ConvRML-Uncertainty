"""Build spatial maps and measure raw RGB intervals for one test image."""

import numpy as np
from scipy.ndimage import gaussian_filter


def _rgb_images(*images):
    arrays = [np.asarray(image) for image in images]
    shape = arrays[0].shape
    if len(shape) != 3 or shape[0] != 3 or min(shape) < 1:
        raise ValueError("Expected one RGB image with shape (3, H, W)")
    for image in arrays:
        if image.shape != shape or not np.isfinite(image).all():
            raise ValueError("All images must have matching shapes and finite values")
        if not np.issubdtype(image.dtype, np.floating):
            raise ValueError("Use floating-point images in the same intensity units")
    return arrays


def error_and_width(prediction, target, lower, upper, *, absolute_width=False):
    """Return 2D RGB-averaged error and width. Use absolute_width=True for QUTCC."""
    prediction, target, lower, upper = _rgb_images(prediction, target, lower, upper)
    error = np.abs(prediction - target)
    width = upper - lower
    if absolute_width:
        width = np.abs(width)
    return error.mean(axis=0), width.mean(axis=0)


def gaussian_blur(spatial_map, sigma=2.0):
    """Smooth one completed 2D map; sigma is in pixels, with reflected edges."""
    spatial_map = np.asarray(spatial_map, dtype=np.float64)
    if spatial_map.ndim != 2 or not spatial_map.size or not np.isfinite(spatial_map).all():
        raise ValueError("Expected a nonempty, finite 2D map")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    return gaussian_filter(spatial_map, sigma=sigma, mode="reflect")


def interval_metrics(target, lower, upper):
    """Raw coverage, mean nonnegative width and crossing rate over RGB values."""
    target, lower, upper = _rgb_images(target, lower, upper)
    return {
        "coverage": float(np.mean((lower <= target) & (target <= upper))),
        "mean_interval_width": float(np.maximum(upper - lower, 0).mean(dtype=np.float64)),
        "crossing": float(np.mean(upper < lower)),
    }


def flatten_spatial_maps(error, width):
    error, width = np.asarray(error), np.asarray(width)
    if error.ndim != 2 or error.shape != width.shape or not error.size:
        raise ValueError("Expected matching nonempty 2D error and uncertainty maps")
    if not np.isfinite(error).all() or not np.isfinite(width).all() or np.any(error < 0):
        raise ValueError("Maps must be finite and absolute errors must be nonnegative")
    return error.ravel(), width.ravel()
