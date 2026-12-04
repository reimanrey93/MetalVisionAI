"""Export trained segmentation models for deployment."""

import argparse
import json
from pathlib import Path

import torch


ROOT = Path("/DATA/ralfonso/MetalVisionAI")

MODELS = {
    "unet": {
        "experiment": "unet_resnet34_baseline_v1",
        "filename": "metalvision_unet_v1.pth"
    },
    "segformer": {
        "experiment": "segformer_mit_b2_baseline_v1",
        "filename": "metalvision_segformer_v1.pth"
    }
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(MODELS),
        default="unet"
    )

    parser.add_argument(
        "--overwrite",
        action="store_true"
    )

    args = parser.parse_args()

    spec = MODELS[args.model]
    experiment = spec["experiment"]

    checkpoint_path = (
        ROOT / "checkpoints" /
        experiment / "model_best.pth"
    )

    calibration_path = (
        ROOT / "results" /
        experiment /
        "industrial_evaluation" /
        "calibration.json"
    )

    output = ROOT / "deployment"
    output.mkdir(parents=True, exist_ok=True)

    destination = output / spec["filename"]

    if destination.exists() and not args.overwrite:
        raise FileExistsError(
            f"{destination} already exists. "
            "Use --overwrite to replace it."
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    with open(calibration_path) as f:
        calibration = json.load(f)

    model_config = dict(checkpoint["config"]["model"])
    model_config.setdefault("architecture", args.model)

    assert model_config["architecture"].lower() == args.model
    assert len(calibration["thresholds"]) == 4
    assert len(calibration["min_areas"]) == 4

    artifact = {
        "format_version": 2,
        "model_id": args.model,
        "experiment": experiment,

        "model_state_dict":
            checkpoint["model_state_dict"],

        "model_config": model_config,
        "calibration": calibration,

        "height": 256,
        "width": 1600,
        "num_classes": 4,

        "best_epoch": checkpoint["best_epoch"],
        "best_validation_dice": checkpoint["best_dice"]
    }

    torch.save(artifact, destination)

    print("\n=== MODEL EXPORT ===")
    print("Architecture:", args.model)
    print("Experiment:", experiment)
    print("Model exported:", destination)
    print("Size (MiB):", destination.stat().st_size / 1024**2)
    print("Best epoch:", artifact["best_epoch"])
    print("Validation Dice:", artifact["best_validation_dice"])
    print("Calibration:", calibration)


if __name__ == "__main__":
    main()
