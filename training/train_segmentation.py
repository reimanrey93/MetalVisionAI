"""Train MetalVisionAI segmentation architectures."""

import argparse
import json
import random
import time

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.severstal import SeverstalDataset
from src.models.factory import build_model

from src.segmentation.losses import (
    WeightedBCEDiceLoss,
    calculate_class_weights
)

from src.segmentation.metrics import (
    SegmentationMetrics
)


def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):

    seed = torch.initial_seed() % (2**32)

    random.seed(seed)
    np.random.seed(seed)

    cv2.setNumThreads(0)

    dataset = torch.utils.data.get_worker_info().dataset

    if hasattr(dataset.transform, "set_random_seed"):
        dataset.transform.set_random_seed(seed)


def run_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer=None,
    scaler=None,
    use_amp=True,
    max_batches=None
):

    training = optimizer is not None

    model.train(training)

    metrics = SegmentationMetrics()

    total_loss = 0.0
    total_samples = 0

    start = time.perf_counter()

    progress = tqdm(
        loader,
        desc="Train" if training else "Validation"
    )

    for i, batch in enumerate(progress):

        images = batch["image"].to(
            device, non_blocking=True
        )

        targets = batch["mask"].to(
            device, non_blocking=True
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp
            ):

                logits = model(images)
                loss = criterion(logits, targets)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss detected")

            if training:

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

        batch_size = images.shape[0]

        total_samples += batch_size

        total_loss += loss.item() * batch_size

        metrics.update(logits.detach(), targets)

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}"
        )

        if max_batches and i + 1 >= max_batches:
            break

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    result = metrics.compute()

    result["loss"] = total_loss / total_samples
    result["seconds"] = elapsed

    result["images_per_second"] = (
        total_samples / elapsed
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/baseline_unet.yaml"
    )

    parser.add_argument("--gpu", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)

    settings = config["training"]
    data = config["data"]

    if args.gpu is not None:
        settings["gpu"] = args.gpu

    if args.epochs is not None:
        settings["epochs"] = args.epochs

    if args.batch_size is not None:
        settings["batch_size"] = args.batch_size

    if args.smoke_test:
        settings["epochs"] = 1

    seed = config["project"]["seed"]

    seed_everything(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    device = torch.device(
        f"cuda:{settings['gpu']}"
    )

    torch.cuda.set_device(device)

    cv2.setNumThreads(0)

    torch.backends.cudnn.benchmark = True

    use_amp = settings["mixed_precision"]

    experiment = config["output"]["experiment_name"]

    if args.smoke_test:
        experiment += "_smoke"

    output = Path(config["output"]["root"])

    run_dir = output / "experiments" / experiment

    checkpoint_dir = (
        output / "checkpoints" / experiment
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if (run_dir / "history.csv").exists():
        raise RuntimeError(
            f"Experiment already exists: {run_dir}. "
            "Use a new experiment name."
        )

    with open(run_dir / "config.yaml", "w") as file:
        yaml.safe_dump(config, file)

    train_dataset = SeverstalDataset(
        data["root"],
        Path(data["splits"]) / "train.csv",
        training=True
    )

    val_dataset = SeverstalDataset(
        data["root"],
        Path(data["splits"]) / "val.csv",
        training=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common = {
        "batch_size": settings["batch_size"],
        "num_workers": settings["num_workers"],
        "pin_memory": True,
        "worker_init_fn": seed_worker,
        "persistent_workers": (
            settings["num_workers"] > 0
        )
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common
    )

    model = build_model(
        config["model"]
    ).to(device)

    weights = calculate_class_weights(
        Path(data["root"]) / "train.csv",
        Path(data["splits"]) / "train.csv",
        height=data["height"],
        width=data["width"]
    )

    criterion = WeightedBCEDiceLoss(
        weights,
        bce_weight=config["loss"]["bce_weight"],
        dice_weight=config["loss"]["dice_weight"]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings["learning_rate"],
        weight_decay=settings["weight_decay"]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-7
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    writer = SummaryWriter(
        str(run_dir / "tensorboard")
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("\n=== TRAINING CONFIGURATION ===")
    print("Experiment:", experiment)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Parameters:", f"{parameters:,}")
    print("Class weights:", weights.tolist())
    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))
    print("Batch size:", settings["batch_size"])
    print("Epochs:", settings["epochs"])
    print("Mixed precision:", use_amp)

    with open(run_dir / "model_info.json", "w") as file:

        json.dump({
            "parameters": parameters,
            "class_weights": weights.tolist(),
            "gpu": torch.cuda.get_device_name(device),
            "pytorch": torch.__version__,
            "smoke_test": args.smoke_test
        }, file, indent=4)

    best_dice = -1.0
    best_epoch = 0
    no_improvement = 0

    history = []

    try:

        for epoch in range(1, settings["epochs"] + 1):

            torch.cuda.reset_peak_memory_stats(device)

            print(
                f"\n=== EPOCH {epoch}/"
                f"{settings['epochs']} ==="
            )

            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                scaler=scaler,
                use_amp=use_amp,
                max_batches=10 if args.smoke_test else None
            )

            val_metrics = run_epoch(
                model,
                val_loader,
                criterion,
                device,
                use_amp=use_amp,
                max_batches=10 if args.smoke_test else None
            )

            val_dice = val_metrics["macro_dice"]

            current_lr = optimizer.param_groups[0]["lr"]

            scheduler.step(val_dice)

            row = {
                "epoch": epoch,
                "lr": current_lr,
                "gpu_peak_memory_mb": (
                    torch.cuda.max_memory_allocated(device)
                    / 1024**2
                )
            }

            for phase, values in [
                ("train", train_metrics),
                ("val", val_metrics)
            ]:

                for name, value in values.items():

                    row[f"{phase}_{name}"] = value

                    writer.add_scalar(
                        f"{phase}/{name}",
                        value,
                        epoch
                    )

            writer.add_scalar(
                "training/learning_rate",
                current_lr,
                epoch
            )

            history.append(row)

            pd.DataFrame(history).to_csv(
                run_dir / "history.csv",
                index=False
            )

            print(
                f"Train loss: {train_metrics['loss']:.5f} | "
                f"Val loss: {val_metrics['loss']:.5f}"
            )

            print(
                f"Val Dice: {val_dice:.5f} | "
                f"Val IoU: {val_metrics['macro_iou']:.5f}"
            )

            for c in range(1, 5):

                print(
                    f"Class {c} Dice: "
                    f"{val_metrics[f'class_{c}_dice']:.5f}"
                )

            improved = val_dice > best_dice

            if improved:

                best_dice = val_dice
                best_epoch = epoch
                no_improvement = 0

            else:
                no_improvement += 1

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "best_dice": best_dice,
                "best_epoch": best_epoch,
                "config": config,
                "val_metrics": val_metrics,
                "smoke_test": args.smoke_test
            }

            torch.save(
                checkpoint,
                checkpoint_dir / "model_last.pth"
            )

            if improved:

                torch.save(
                    checkpoint,
                    checkpoint_dir / "model_best.pth"
                )

                print("Best checkpoint saved.")

            print(
                "Peak GPU memory:",
                f"{row['gpu_peak_memory_mb']:.1f} MB"
            )

            if (
                no_improvement
                >= settings["early_stopping_patience"]
            ):

                print("Early stopping triggered.")
                break

            writer.flush()

    finally:
        writer.close()

    print("\n=== TRAINING FINISHED ===")
    print("Best epoch:", best_epoch)
    print("Best validation Dice:", best_dice)
    print("Checkpoints:", checkpoint_dir)
    print("Results:", run_dir)


if __name__ == "__main__":
    main()
