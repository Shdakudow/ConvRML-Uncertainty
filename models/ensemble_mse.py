"""MSE reconstruction ablation for the six-channel deep ensemble.

Each member uses the shared ConvNeXt backbone with six output channels.
MSE supervises the three RGB mean channels. The variance channels receive
no direct supervision. Interval variance comes from variation across member means.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .common import load_legacy_backbone_keys
from .ensemble_nll import DeepEnsemble as EnsembleBase


class MSEEnsembleMember(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.backbone = base_model
        self.register_load_state_dict_pre_hook(load_legacy_backbone_keys)

    def forward(self, image):
        mean, raw_variance = self.backbone(image).chunk(2, dim=1)
        variance = F.softplus(raw_variance) + 1e-6
        return mean, variance

    def loss(self, image, target):
        mean, _ = self(image)
        return F.mse_loss(mean, target)


class DeepEnsemble(EnsembleBase):
    def moments(self, image):
        means = torch.stack([member(image)[0] for member in self.members])
        variance, mean = torch.var_mean(means, dim=0, unbiased=False)
        return mean, variance
