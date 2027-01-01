"""Train one uncertainty method for 50 epochs on paired RGB images."""

import argparse
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from dataloader import get_loaders
from models import make_model
from models.ensemble_nll import DeepEnsemble

EPOCHS = 50
RECOVERY_SECONDS = 300


def learning_rate(step, total_steps):
    """Nine-epoch linear warmup, then cosine decay to 1e-9 at epoch 50."""
    progress = step / (total_steps - 1)
    warmup = 9 / EPOCHS
    if progress <= warmup:
        return 1e-5 + (1e-4 - 1e-5) * progress / warmup
    # Personal choice
    cosine = (1 + math.cos(math.pi * (progress - warmup) / (1 - warmup))) / 2
    return 1e-9 + (1e-4 - 1e-9) * cosine


def train_epoch(
    model, loader, optimizer, device, global_step, total_steps,
    progress=None, checkpoint_callback=None,
):
    """Train each ensemble member with its own order of this epoch's batches."""
    model.train()
    members = model.members if isinstance(model, DeepEnsemble) else [model]
    if progress is None:
        progress = {}
    if not progress:
        # Save batch indices and the cursor so interrupted epochs can continue.
        batches = list(loader.batch_sampler)
        orders = [batches]
        if isinstance(model, DeepEnsemble):
            orders = [
                [batches[index] for index in torch.randperm(len(batches)).tolist()]
                for _ in members
            ]
        progress.update(orders=orders, member=0, batch=0, loss_sum=0.0, count=0)

    for member_index in range(progress["member"], len(members)):
        member = members[member_index]
        batch_order = progress["orders"][member_index]
        first_batch = progress["batch"]
        member_loader = DataLoader(
            loader.dataset, batch_sampler=batch_order[first_batch:],
            num_workers=loader.num_workers, collate_fn=loader.collate_fn,
            pin_memory=loader.pin_memory,
            # Worker setup must not consume the model's restored RNG stream.
            generator=torch.Generator().manual_seed(777),
        )
        for batch_index, (measurement, target) in enumerate(member_loader, first_batch):
            measurement, target = measurement.to(device), target.to(device)
            step = global_step + batch_index
            schedule_progress = step / (total_steps - 1)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps)
                group["weight_decay"] = 1e-4 * (1 + math.cos(math.pi * schedule_progress)) / 2
            # Inactive members must have no gradients so AdamW skips them.
            optimizer.zero_grad()
            # Accumulate the batch mean, including the final nine-image batch.
            loss = 0.0
            for x, y in zip(measurement.split(2), target.split(2)):
                weighted = member.loss(x, y) * (len(x) / len(measurement))
                (weighted / len(members)).backward()
                loss += weighted.detach().item()
            optimizer.step()
            progress["loss_sum"] += loss * len(measurement)
            progress["count"] += len(measurement)
            progress["member"] = member_index
            progress["batch"] = batch_index + 1
            if progress["batch"] == len(batch_order):
                progress["member"] += 1
                progress["batch"] = 0
            if checkpoint_callback is not None:
                checkpoint_callback(progress)
    return progress["loss_sum"] / progress["count"], global_step + len(loader)


def save_checkpoint(checkpoint, path):
    """Replace a recovery file only after the complete new file is written."""
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def rng_state():
    """Capture the random streams used by quantiles and dropout."""
    return dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    """Restore streams after reconstructing the model and optimizer."""
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@torch.inference_mode()
def validate(model, loader, perceptual, device):
    """Measure reconstruction only; calibration is a separate held-out step."""
    model.eval()
    # Fresh metric objects keep each validation epoch's statistics separate.
    # Reducing over C/H/W preserves mean per-image PSNR rather than global PSNR.
    psnr = PeakSignalNoiseRatio(data_range=1.0, dim=(1, 2, 3)).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_sum = 0.0
    count = 0
    for measurement, target in loader:
        measurement, target = measurement.to(device), target.to(device)
        prediction = torch.cat([model.center(x) for x in measurement.split(2)])
        psnr.update(prediction, target)
        ssim.update(prediction, target)
        # Evaluate LPIPS on a clipped copy; PSNR and SSIM use raw predictions.
        lpips_sum += float(perceptual(prediction.clip(0, 1), target).sum())
        perceptual.reset()
        count += len(measurement)
    return dict(
        psnr=float(psnr.compute()), ssim=float(ssim.compute()), lpips=lpips_sum / count
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--model", choices=["qutcc", "im2im"], required=True
    )
    parser.add_argument("--model-size", choices=["five_stage"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.manual_seed(777)  # personal preference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader = get_loaders(args.manifest)
    _, sample_target = train_loader.dataset[0]
    height, width = sample_target.shape[-2:]
    model = make_model(args.model, height, width, len(train_loader.dataset), model_size=args.model_size).to(device)
    depths = [len(stage) for stage in model.backbone.encoder.stages]
    assert depths == [3, 3, 27, 3, 3]
    assert model.backbone.encoder.dims == (128, 256, 512, 1024, 2048)
    assert model.backbone.decoder.FNN1007.f[0].in_channels == 3968
    print(json.dumps(dict(method=args.model, backbone=args.model_size, depths=depths,
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        device=torch.cuda.get_device_name(), seed=777, batch=train_loader.batch_size,
        train=len(train_loader.dataset), validation=len(validation_loader.dataset),
        resolution=[height, width], epochs=EPOCHS)), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    perceptual = (
        LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True, reduction="none"
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )

    total_steps = EPOCHS * len(train_loader)
    args.output.mkdir(parents=True, exist_ok=True)
    history, global_step = [], 0
    best_ssim = -float("inf")
    best_checkpoint = None
    completed_epoch = 0
    train_progress = {}
    if args.resume is not None:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        assert (saved["method"], saved["model_size"]) == (args.model, args.model_size)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, global_step = saved["history"], saved["global_step"]
        completed_epoch = saved["epoch"]
        best_ssim, best_checkpoint = saved["best_ssim"], saved["best_checkpoint"]
        train_progress = saved["train_progress"] or {}
        restore_rng(saved["rng"])
        del saved

    last_recovery = -float("inf")

    def checkpoint_state(completed, progress):
        return dict(
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            epoch=completed, method=args.model, model_size=args.model_size, history=history,
            height=height, width=width, dataset_size=len(train_loader.dataset),
            global_step=global_step, train_progress=progress,
            best_ssim=best_ssim, best_checkpoint=best_checkpoint, rng=rng_state(),
        )

    def save_recovery(progress):
        nonlocal last_recovery
        if time.monotonic() - last_recovery < RECOVERY_SECONDS:
            return
        save_checkpoint(checkpoint_state(epoch - 1, progress), args.output / "latest.pt")
        last_recovery = time.monotonic()
        print(json.dumps(dict(phase="training", epoch=epoch,
                              member=progress["member"], batch=progress["batch"],
                              batches_per_member=len(train_loader),
                              loss=progress["loss_sum"] / progress["count"])), flush=True)

    # Training loop
    for epoch in range(completed_epoch + 1, EPOCHS + 1):
        loss, global_step = train_epoch(
            model, train_loader, optimizer, device, global_step, total_steps,
            progress=train_progress, checkpoint_callback=save_recovery,
        )
        train_progress = {}
        scores = validate(model, validation_loader, perceptual, device)
        # Writing result to json
        row = dict(
            epoch=epoch,
            loss=loss,
            **scores,
            learning_rate=optimizer.param_groups[0]["lr"],
            weight_decay=optimizer.param_groups[0]["weight_decay"],
        )
        if args.model == "mcdropout":
            row["validation_passes"] = model.mc_passes
        history.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

        # Checkpoint
        if scores["ssim"] > best_ssim:
            best_ssim = scores["ssim"]
            best_checkpoint = dict(
                # Clone CPU tensors so later optimizer updates cannot change
                # the saved best weights, including BatchNorm buffers.
                model={
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                },
                epoch=epoch,
                method=args.model, model_size=args.model_size,
                validation_ssim=best_ssim,
                height=height,
                width=width,
                dataset_size=len(train_loader.dataset),
            )
        if epoch % 5 == 0:
            torch.save(
                dict(best_checkpoint, selected_through_epoch=epoch),
                args.output / f"best_through_epoch_{epoch:03d}.pt",
            )
        save_checkpoint(checkpoint_state(epoch, None), args.output / "latest.pt")


if __name__ == "__main__":
    main()
