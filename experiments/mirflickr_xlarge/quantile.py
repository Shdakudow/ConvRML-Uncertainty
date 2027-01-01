"""QUTCCCalibration from paired_diagnostics_20261215/calibration/calibration.py."""
import torch


class QUTCCCalibration:
    """Fit shared lower and upper quantile inputs on held-out calibration images."""

    def __init__(self, model):
        self.model = model
        self.parameters = {}

    @torch.inference_mode()
    def fit(self, loader, device):
        """12-step bisection for each of q_lo and q_hi independently (resolution 1/4096).
        Per-tail miss budget: (α − (1 − α)/n)/2 to correct for finite n. Joint coverage verified after.
        """
        self.model.eval()
        n = len(loader.dataset)
        target_risk = (0.1 - 0.9 / n) / 2
        left, right = [0.0, 0.0], [1.0, 1.0]
        selected = [0.0, 1.0]
        # Twelve bisections narrow each unit q bracket to 1/4096 (about 0.00024).
        for _ in range(12):
            qs = [(lo + hi) / 2 for lo, hi in zip(left, right)]
            misses, pixels = [0, 0], 0
            for measurement, target in loader:
                measurement, target = measurement.to(device), target.to(device)
                lower = self.model(measurement, qs[0])
                upper = self.model(measurement, qs[1])
                misses[0] += int((target < lower).sum())
                misses[1] += int((target > upper).sum())
                pixels += target.numel()
            if misses[0] / pixels <= target_risk:
                left[0] = selected[0] = qs[0]
            else:
                right[0] = qs[0]
            if misses[1] / pixels <= target_risk:
                right[1] = selected[1] = qs[1]
            else:
                left[1] = qs[1]
        self.parameters = dict(
            lower_q=selected[0],
            upper_q=selected[1],
            procedure="QUTCC quantile search",
        )

        # Measure the actual joint coverage of the selected quantile bounds.
        covered = total = crossed = 0
        for measurement, target in loader:
            measurement, target = measurement.to(device), target.to(device)
            _, lower, upper = self.predict(measurement)
            covered += int(((target >= lower) & (target <= upper)).sum())
            crossed += int((lower > upper).sum())
            total += target.numel()
        self.parameters.update(
            n_images=n,
            target_coverage=0.9,
            calibration_coverage=covered / total,
            crossing=crossed / total,
            target_met=covered / total >= 0.9,
        )
        return self.parameters

    @torch.inference_mode()
    def predict(self, image):
        """Evaluate model at (q_lo, q_hi) to produce the calibrated interval."""
        return self.model.bounds(
            image, self.parameters["lower_q"], self.parameters["upper_q"]
        )
