"""Evaluate a released MIRFLICKR checkpoint on the paired test split."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from calibration.calibration import KRCPS, QUTCCCalibration
from calibration.global_grid import GlobalGridCalibration, scaled_bounds
from dataloader import ImagePairs
from evaluation.diagnostics import summarize
from models import make_model
from models.common import gaussian_interval_from_mean_variance


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["qutcc", "im2im", "ensemble_mse", "mcdropout"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = Path(__file__).resolve().parents[1] / "weights/mirflickr" / args.method
    metadata = json.loads((folder / "results.json").read_text())
    for path, key in [(args.checkpoint, "checkpoint_sha256"), (args.manifest, "manifest_sha256")]:
        if digest(path) != metadata[key]:
            raise ValueError(f"{path} differs from the released {key}")
    saved = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    method = args.method
    model = make_model("ensemble" if method == "ensemble_mse" else method,
                       saved["height"], saved["width"], saved["dataset_size"])
    model.load_state_dict({k.replace("baseModel.", "backbone."): v for k,v in saved["model"].items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    params = torch.load(folder / "calibration.pt", map_location="cpu", weights_only=True)["parameters"]
    if method == "ensemble_mse":
        def predict(x):
            means = torch.stack([member(x)[0] for member in model.members])
            center = means.mean(dim=0)
            lo, hi = gaussian_interval_from_mean_variance(center, means.var(dim=0, unbiased=False))
            return center, *scaled_bounds(center, lo, hi, params["scale"])
    else:
        if method == "mcdropout":
            calibrator = GlobalGridCalibration(model, method)
        else:
            calibrator = (KRCPS if method == "im2im" else QUTCCCalibration)(model)
        calibrator.parameters = params
        predict = calibrator.predict

    def images():
        for x,y in DataLoader(ImagePairs(args.manifest, "test"), batch_size=4, num_workers=2):
            pred, lo, hi = predict(x.to(device))
            yield from zip(pred.cpu().numpy(), y.numpy(), lo.cpu().numpy(), hi.cpu().numpy())

    torch.manual_seed(777)
    with torch.inference_mode():
        result = summarize(images(), absolute_width=(method == "qutcc"))
    result.update(method=method, checkpoint_sha256=metadata["checkpoint_sha256"],
                  manifest_sha256=metadata["manifest_sha256"], epoch=saved["epoch"], seed=777)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
