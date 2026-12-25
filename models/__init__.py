"""The four models use the same ConvNeXt reconstruction backbone."""

from ConvNeXt import ConvRecon
from .ensemble_nll import DeepEnsemble, DeepEnsembleMember
from .ensemble_mse import DeepEnsemble as MSEEnsemble, MSEEnsembleMember
from .im2im import Im2im
from .mcdropout import MCDropout
from .qutcc import QUTCC


def make_model(name, height, width, dataset_size, *, model_size="tiny", ensemble_members=10):
    """Build a Tiny or Small model. Both encoders share the same decoder widths."""
    def backbone(channels=3):
        return ConvRecon(3, height, width, model_size=model_size, out_channels=channels)

    factories = {
        "qutcc": lambda: QUTCC(backbone()),
        "im2im": lambda: Im2im.from_convnext(height, width, model_size=model_size),
        "ensemble": lambda: DeepEnsemble(
            [DeepEnsembleMember(backbone(6)) for _ in range(ensemble_members)]  # RGB mean and variance.
        ),
        "ensemble_mse": lambda: MSEEnsemble(
            [MSEEnsembleMember(backbone(6)) for _ in range(ensemble_members)]
        ),
        "mcdropout": lambda: MCDropout(backbone(), dataset_size),
    }
    return factories["ensemble" if name == "ensemble_nll" else name]()


def model_from_checkpoint(checkpoint):
    """Restore a complete model. Releases predating model_size used ConvNeXt-Tiny."""
    model = make_model(
        checkpoint["method"], checkpoint["height"], checkpoint["width"],
        checkpoint["dataset_size"], model_size=checkpoint.get("model_size", "tiny"),
    )
    model.load_state_dict(checkpoint["model"])
    return model
