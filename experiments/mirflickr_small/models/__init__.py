"""MIRFLICKR depth experiment using the Small encoder with the original decoder."""

from ConvNeXt import ConvRecon
from .ensemble import DeepEnsemble, DeepEnsembleMember
from .im2im import Im2im
from .mcdropout import MCDropout
from .qutcc import QUTCC


def make_model(name, height, width, dataset_size):
    def backbone(channels=3):
        return ConvRecon(3, height, width, model_size="small", out_channels=channels)

    factories = {
        "qutcc": lambda: QUTCC(backbone()),
        "im2im": lambda: Im2im(backbone(9)),
        "ensemble": lambda: DeepEnsemble(
            [DeepEnsembleMember(backbone(6)) for _ in range(10)]
        ),
        "mcdropout": lambda: MCDropout(backbone(), dataset_size),
    }
    return factories[name]()
