"""Run both diagnostics in one pass over model predictions."""
from tempfile import TemporaryDirectory

from evaluation.patch_error_correlations import PatchErrorCorrelations
from evaluation.width_stratified_risk import WidthStratifiedRisk


def summarize(images, *, absolute_width=False, scenes=None):
    """Consume (prediction, target, lower, upper) CHW images, in split order."""
    correlations = PatchErrorCorrelations()
    with TemporaryDirectory() as folder:
        risk = WidthStratifiedRisk(folder)
        for index,(prediction,target,lower,upper) in enumerate(images):
            before = len(correlations.image_means)
            correlations.update(prediction, target, lower, upper, absolute_width=absolute_width)
            if scenes is not None:
                pair = correlations.image_means[-1] if len(correlations.image_means)>before else (None,None)
                scenes[index].update(patch_pearson=pair[0],patch_spearman=pair[1])
            risk.update(target, lower, upper)
        return {**risk.result(), **correlations.result()}
