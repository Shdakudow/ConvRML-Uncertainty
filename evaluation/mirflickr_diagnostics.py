"""Evaluate a released or locally calibrated MIRFLICKR checkpoint on the paired test split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from calibration.calibration import KRCPS, QUTCCCalibration
from calibration.empirical_k5 import EmpiricalK5
from calibration.global_grid import GlobalGridCalibration
from dataloader import ImagePairs
from evaluation.diagnostics import summarize
from models import model_from_checkpoint


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["qutcc", "im2im", "ensemble_mse", "mcdropout"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--parameters", type=Path, help="Fitted parameters.pt for a local Tiny or Small model")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "weights/mirflickr" / args.method
    fit = torch.load(args.parameters or folder / "calibration.pt", map_location="cpu", weights_only=True)
    metadata = fit["provenance"] if args.parameters else json.loads((folder / "results.json").read_text())
    for path, key in [(args.checkpoint, "checkpoint_sha256"), (args.manifest, "manifest_sha256")]:
        if digest(path) != metadata[key]:
            raise ValueError(f"{path} differs from the fitted {key}")
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    method = args.method
    if saved["method"] != method:
        raise ValueError("The requested method does not match the checkpoint")
    model = model_from_checkpoint(saved)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    params = fit["parameters"]
    if method in ("ensemble_mse", "mcdropout"):
        calibrator = GlobalGridCalibration(model, method)
    elif method == "im2im":
        calibrator = EmpiricalK5(model) if "scale_map" in params else KRCPS(model)
    else:
        calibrator = QUTCCCalibration(model)
    calibrator.parameters = params

    def images():
        for x,y in DataLoader(ImagePairs(args.manifest, "test"), batch_size=4, num_workers=2):
            pred, lo, hi = calibrator.predict(x.to(device))
            yield from zip(pred.cpu().numpy(), y.numpy(), lo.cpu().numpy(), hi.cpu().numpy())

    torch.manual_seed(777)
    with torch.inference_mode():
        result = summarize(images(), absolute_width=(method == "qutcc"))
    result.update(method=method, model_size=saved.get("model_size", "tiny"),
                  checkpoint_sha256=metadata["checkpoint_sha256"],
                  manifest_sha256=metadata["manifest_sha256"], epoch=saved["epoch"], seed=777)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
