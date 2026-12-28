"""Train one uncertainty method for 50 epochs on paired RGB images."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from ConvNeXt.backbone import ENCODER_SPECS
from dataloader import get_loaders
from models import make_model
from models.common import INITIAL_WEIGHT_DECAY
from models.ensemble_nll import DeepEnsemble

EPOCHS = 50


def learning_rate(step, total_steps):
    """Nine-epoch linear warmup, then cosine decay to 1e-9 at epoch 50."""
    progress = step / (total_steps - 1)
    warmup = 9 / EPOCHS
    if progress <= warmup:
        return 1e-5 + (1e-4 - 1e-5) * progress / warmup
    cosine = (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))) / 2
    return 1e-9 + (1e-4 - 1e-9) * cosine


def train_epoch(member, loader, optimizer, device, global_step, total_steps, loss_divisor=1):
    member.train()
    loss_sum = 0.0
    images_seen = 0
    for batch_index, (measurement, target) in enumerate(loader):
        measurement, target = measurement.to(device), target.to(device)
        step = global_step + batch_index
        schedule_progress = step / (total_steps - 1)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, total_steps)
            # Weight decay also follows a cosine schedule, decaying to 0 by the final step.
            group["weight_decay"] = INITIAL_WEIGHT_DECAY * (1 + math.cos(math.pi * schedule_progress)) / 2
        optimizer.zero_grad()
        loss = member.loss(measurement, target)
        (loss / loss_divisor).backward()
        optimizer.step()
        loss_sum += loss.item() * len(measurement)
        images_seen += len(measurement)
    return loss_sum / images_seen


def save_checkpoint(checkpoint, path):
    """Atomically replace a checkpoint file: writes to a temporary path first, then renames, ensuring the destination is never partially written."""
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def rng_state():
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def member_batches(loader, epoch, member_index):
    """Share batch membership, with an independent batch order for each member."""
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(777 + epoch).get_state())
        batches = list(loader.batch_sampler)
    generator = torch.Generator().manual_seed(777 + 10 * epoch + member_index)
    return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]


def _make_member_loader(train_loader, batch_order):
    return DataLoader(
        train_loader.dataset, batch_sampler=batch_order,
        num_workers=train_loader.num_workers, collate_fn=train_loader.collate_fn,
        pin_memory=train_loader.pin_memory,
        # A fixed generator seed for DataLoader workers prevents worker initialisation from advancing the main-process RNG state restored at epoch start.
        generator=torch.Generator().manual_seed(777),
    )


@torch.inference_mode()
def validate(model, loader, perceptual, device):
    model.eval()
    # Reducing over C/H/W preserves mean per-image PSNR rather than global PSNR.
    psnr = PeakSignalNoiseRatio(data_range=1.0, dim=(1, 2, 3)).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_sum = 0.0
    count = 0
    for measurement, target in loader:
        measurement, target = measurement.to(device), target.to(device)
        prediction = model.center(measurement)
        psnr.update(prediction, target)
        ssim.update(prediction, target)
        # LPIPS is evaluated on predictions clipped to [0, 1]; PSNR and SSIM accept raw (unclipped) predictions.
        lpips_sum += float(perceptual(prediction.clip(0, 1), target).sum())
        perceptual.reset()
        count += len(measurement)
    return dict(
        psnr=float(psnr.compute()), ssim=float(ssim.compute()), lpips=lpips_sum / count
    )


def train(model, train_loader, validation_loader, optimizer, device,
          total_steps, completed_epoch, history, global_step,
          best_ssim, best_checkpoint, args):
    _, sample_target = train_loader.dataset[0]
    height, width = sample_target.shape[-2:]

    perceptual = None if args.ensemble_member is not None else (
        LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True, reduction="none")
        .to(device).eval().requires_grad_(False)
    )

    for epoch in range(completed_epoch + 1, EPOCHS + 1):
        if args.ensemble_member is not None:
            members = model.members
            orders = [member_batches(train_loader, epoch, args.ensemble_member)]
        elif isinstance(model, DeepEnsemble):
            batches = list(train_loader.batch_sampler)
            members = model.members
            orders = [
                [batches[i] for i in torch.randperm(len(batches)).tolist()]
                for _ in members
            ]
        else:
            members = [model]
            orders = [list(train_loader.batch_sampler)]
        divisor = 10 if args.ensemble_member is not None else len(members)
        losses = [
            train_epoch(
                member, _make_member_loader(train_loader, order),
                optimizer, device, global_step, total_steps, loss_divisor=divisor,
            )
            for member, order in zip(members, orders)
        ]
        loss = sum(losses) / len(losses)
        global_step += len(train_loader)

        scores = (validate(model, validation_loader, perceptual, device)
                  if args.ensemble_member is None else {})
        row = dict(epoch=epoch, loss=loss, **scores,
                   learning_rate=optimizer.param_groups[0]["lr"],
                   weight_decay=optimizer.param_groups[0]["weight_decay"])
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

        metadata = dict(method=args.model, model_size=args.model_size, epoch=epoch,
                        height=height, width=width, dataset_size=len(train_loader.dataset))
        if args.ensemble_member is not None:
            metadata["ensemble_member"] = args.ensemble_member
            save_checkpoint(dict(model=model.state_dict(), **metadata),
                            args.output / f"epoch_{epoch:03d}.pt")
        elif scores["ssim"] > best_ssim:
            best_ssim = scores["ssim"]
            best_checkpoint = dict(
                # Clones to CPU so that subsequent optimizer updates do not mutate
                # the saved weights; BatchNorm buffers are included in state_dict and must also be cloned.
                model={
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                validation_ssim=best_ssim, **metadata,
            )
        # Snapshot the best model so far every 5 epochs for mid-run analysis.
        if args.ensemble_member is None and epoch % 5 == 0:
            torch.save(
                dict(best_checkpoint, selected_through_epoch=epoch),
                args.output / f"best_through_epoch_{epoch:03d}.pt",
            )
        save_checkpoint(dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            history=history, **metadata,
            global_step=global_step, best_ssim=best_ssim, best_checkpoint=best_checkpoint,
            rng=rng_state(),
        ), args.output / "latest.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model", choices=["qutcc", "im2im", "ensemble_nll", "ensemble", "ensemble_mse", "mcdropout"], required=True
    )
    parser.add_argument("--model-size", choices=tuple(ENCODER_SPECS),
                        help="ConvNeXt encoder size. Defaults to Tiny or the resumed checkpoint size.")
    parser.add_argument("--ensemble-member", type=int, choices=range(10),
                        help="Train one MSE member (0–9) for joint epoch selection.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.model == "ensemble_nll":
        args.model = "ensemble"  # Stable method ID used in released checkpoints and calibration.

    # Distributed ensemble: torchrun sets RANK automatically; each rank trains one member.
    # Usage: torchrun --nproc_per_node=10 train.py --model ensemble_mse ...
    distributed = args.model in ("ensemble", "ensemble_mse") and "RANK" in os.environ
    if args.ensemble_member is not None:
        if args.model != "ensemble_mse" or distributed:
            parser.error("--ensemble-member requires ensemble_mse in a standalone process")
        args.output = args.output / f"member_{args.ensemble_member:02d}"
    if distributed:
        rank = int(os.environ["RANK"])
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        args.output = args.output / f"member_{rank:02d}"
    else:
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    saved = None
    if args.resume is not None:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        size = saved.get("model_size", "tiny")
        if args.model_size is not None and args.model_size != size:
            parser.error(f"Checkpoint uses ConvNeXt-{size}, requested {args.model_size}")
        if saved["method"] != args.model or saved.get("ensemble_member") != args.ensemble_member:
            parser.error("Resume requires the same method and ensemble member")
        args.model_size = size
    args.model_size = args.model_size or "tiny"

    torch.manual_seed(777 + rank)
    train_loader, validation_loader = get_loaders(args.manifest)
    _, sample_target = train_loader.dataset[0]
    height, width = sample_target.shape[-2:]

    # Each standalone worker starts at the same point in the initialization
    # sequence as its member in a ten-network ensemble seeded once with 777.
    def build_model(count):
        return make_model(args.model, height, width, len(train_loader.dataset),
                          model_size=args.model_size, ensemble_members=count)

    if args.ensemble_member is not None:
        for _ in range(args.ensemble_member):
            build_model(1)
    model = build_model(1 if distributed or args.ensemble_member is not None else 10)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=INITIAL_WEIGHT_DECAY)

    total_steps = EPOCHS * len(train_loader)
    args.output.mkdir(parents=True, exist_ok=True)
    history, global_step = [], 0
    best_ssim = -float("inf")
    best_checkpoint = None
    completed_epoch = 0

    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, global_step = saved["history"], saved["global_step"]
        completed_epoch = saved["epoch"]
        best_ssim, best_checkpoint = saved["best_ssim"], saved["best_checkpoint"]
        if best_checkpoint is not None:
            best_checkpoint["model_size"] = args.model_size
        restore_rng(saved["rng"])
        saved = None

    train(model, train_loader, validation_loader, optimizer, device,
          total_steps, completed_epoch, history, global_step,
          best_ssim, best_checkpoint, args)


if __name__ == "__main__":
    main()
