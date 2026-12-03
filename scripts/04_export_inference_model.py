"""Export trained weights and inspection calibration."""

import json
from pathlib import Path

import torch

ROOT = Path("/DATA/ralfonso/MetalVisionAI")
EXPERIMENT = "unet_resnet34_baseline_v1"

checkpoint_path = (
    ROOT / "checkpoints" / EXPERIMENT / "model_best.pth"
)

calibration_path = (
    ROOT / "results" / EXPERIMENT /
    "industrial_evaluation" / "calibration.json"
)

output = ROOT / "deployment"
output.mkdir(parents=True, exist_ok=True)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

with open(calibration_path) as f:
    calibration = json.load(f)

artifact = {
    "model_state_dict": checkpoint["model_state_dict"],
    "model_config": checkpoint["config"]["model"],
    "calibration": calibration,
    "height": 256,
    "width": 1600,
    "num_classes": 4,
    "best_epoch": checkpoint["best_epoch"],
    "best_validation_dice": checkpoint["best_dice"]
}

destination = output / "metalvision_unet_v1.pth"

torch.save(artifact, destination)

print("Model exported:", destination)
print("Size (MB):", destination.stat().st_size / 1024**2)
print("Best epoch:", artifact["best_epoch"])
print("Validation Dice:", artifact["best_validation_dice"])
print("Calibration:", calibration)
