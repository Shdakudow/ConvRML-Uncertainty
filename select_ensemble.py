"""Select a single epoch for the 10-member MSE ensemble by joint validation SSIM."""
import argparse
import json
from pathlib import Path

import torch
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from dataloader import get_loaders
from models import make_model
from train import EPOCHS, save_checkpoint, validate


def load_epoch(model, output, epoch):
    for i, member in enumerate(model.members):
        path = output / f"member_{i:02d}" / f"epoch_{epoch:03d}.pt"
        record = torch.load(path, map_location="cpu", weights_only=True)
        expected = (epoch, i, "ensemble_mse", member.backbone.model_size)
        if (record["epoch"], record["ensemble_member"], record["method"], record["model_size"]) != expected:
            raise ValueError(f"Wrong member, epoch or backbone in {path}")
        member.load_state_dict({k.removeprefix("members.0."): v for k, v in record["model"].items()})


def select(manifest, output):
    torch.manual_seed(777)
    train, loader = get_loaders(manifest)
    height, width = loader.dataset[0][1].shape[-2:]
    size = len(train.dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    first = torch.load(output / "member_00/epoch_001.pt", map_location="cpu",
                       weights_only=True, mmap=True)
    model_size = first["model_size"]
    model = make_model("ensemble_mse", height, width, size, model_size=model_size)
    model.to(device).eval()
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True,
                                                 reduction="none").to(device).eval().requires_grad_(False)
    history = output / "history.json"
    rows = json.loads(history.read_text()) if history.exists() else []
    if any(row.get("model_size") != model_size for row in rows):
        raise ValueError("Use a separate output directory for each ensemble run")
    for epoch in range(len(rows) + 1, EPOCHS + 1):
        load_epoch(model, output, epoch)
        scores = validate(model, loader, metric, device)
        rows.append(dict(epoch=epoch, model_size=model_size, **scores))
        tmp = history.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        tmp.replace(history)
        print(rows[-1], flush=True)
    assert [r["epoch"] for r in rows] == list(range(1, EPOCHS + 1))
    best = max(rows, key=lambda r: r["ssim"])
    load_epoch(model, output, best["epoch"])
    weights = dict(
        model={k: v.cpu() for k, v in model.state_dict().items()},
        epoch=best["epoch"], selected_through_epoch=EPOCHS, validation_ssim=best["ssim"],
        method="ensemble_mse", model_size=model_size, members=len(model.members),
        height=height, width=width, dataset_size=size,
    )
    save_checkpoint(weights, output / f"best_through_epoch_{EPOCHS:03d}.pt")
    print("Selected joint checkpoint", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directory containing member_00 to member_09")
    args = parser.parse_args()
    select(args.manifest, args.output)
