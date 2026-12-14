"""Run both diagnostics in one pass over model predictions."""
from tempfile import TemporaryDirectory

from evaluation.patch_error_correlations import PatchErrorCorrelations
from evaluation.width_stratified_risk import WidthStratifiedRisk


def summarize(images, *, absolute_width=False):
    """Consume (prediction, target, lower, upper) CHW images, in split order."""
    correlations = PatchErrorCorrelations()
    with TemporaryDirectory() as folder:
        risk = WidthStratifiedRisk(folder)
        for prediction, target, lower, upper in images:
            correlations.update(prediction, target, lower, upper, absolute_width=absolute_width)
            risk.update(target, lower, upper)
        return {**risk.result(), **correlations.result()}
