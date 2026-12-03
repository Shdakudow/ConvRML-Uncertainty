"""Reconstruction ablation for the six-channel Gaussian ensemble member."""

from torch.nn import functional as F

from .ensemble import DeepEnsembleMember


class MSEEnsembleMember(DeepEnsembleMember):
    def loss(self, image, target):
        """Supervise only the RGB mean. The variance output has no MSE target."""
        mean, _ = self(image)
        return F.mse_loss(mean, target)
