"""Calibrate and evaluate industrial inspection decisions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.severstal import SeverstalDataset
from src.models.factory import build_model


THRESHOLDS = np.arange(0.20, 0.86, 0.05)
MIN_AREAS = [1, 16, 32, 64, 128, 256, 512]


def binary_metrics(pred, target):

    pred = np.asarray(pred, dtype=bool)
    target = np.asarray(target, dtype=bool)

    tp = int(np.sum(pred & target))
    fp = int(np.sum(pred & ~target))
    fn = int(np.sum(~pred & target))
    tn = int(np.sum(~pred & ~target))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-12)
    )

    f2 = (
        5 * precision * recall /
        max(4 * precision + recall, 1e-12)
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "accuracy": (
            (tp + tn) / max(tp + tn + fp + fn, 1)
        ),
        "false_acceptance_rate": (
            fn / max(tp + fn, 1)
        ),
        "false_rejection_rate": (
            fp / max(tn + fp, 1)
        )
    }


def make_loader(config, split):

    data = config["data"]

    dataset = SeverstalDataset(
        data["root"],
        Path(data["splits"]) / f"{split}.csv",
        training=False
    )

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )


@torch.inference_mode()
def collect_predictions(model, loader, device):

    all_counts = []
    all_labels = []
    all_ids = []

    # Pixel confusion matrices for each threshold.
    pixel_tp = np.zeros((len(THRESHOLDS), 4))
    pixel_fp = np.zeros_like(pixel_tp)
    pixel_fn = np.zeros_like(pixel_tp)

    start = time.perf_counter()

    for batch in tqdm(loader, desc="Inference"):

        images = batch["image"].to(
            device, non_blocking=True
        )

        targets = batch["mask"].to(
            device, non_blocking=True
        ) > 0.5

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            logits = model(images)

        probs = torch.sigmoid(logits.float())

        batch_counts = []

        for i, threshold in enumerate(THRESHOLDS):

            pred = probs >= float(threshold)

            counts = pred.sum(dim=(2, 3))

            batch_counts.append(counts.cpu().numpy())

            pixel_tp[i] += (
                pred & targets
            ).sum(dim=(0, 2, 3)).cpu().numpy()

            pixel_fp[i] += (
                pred & ~targets
            ).sum(dim=(0, 2, 3)).cpu().numpy()

            pixel_fn[i] += (
                ~pred & targets
            ).sum(dim=(0, 2, 3)).cpu().numpy()

        all_counts.append(
            np.stack(batch_counts, axis=-1)
        )

        all_labels.append(
            batch["labels"].numpy().astype(bool)
        )

        all_ids.extend(batch["image_id"])

    torch.cuda.synchronize(device)

    return {
        "counts": np.concatenate(all_counts, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "ids": all_ids,
        "pixel_tp": pixel_tp,
        "pixel_fp": pixel_fp,
        "pixel_fn": pixel_fn,
        "seconds": time.perf_counter() - start
    }


def calibrate(validation):

    counts = validation["counts"]
    labels = validation["labels"]

    records = []
    best_config = []

    for c in range(4):

        class_records = []

        for i, threshold in enumerate(THRESHOLDS):

            for area in MIN_AREAS:

                pred = counts[:, c, i] >= area

                metrics = binary_metrics(
                    pred,
                    labels[:, c]
                )

                record = {
                    "class_id": c + 1,
                    "threshold_index": i,
                    "threshold": round(float(threshold), 2),
                    "min_area": area,
                    **metrics
                }

                class_records.append(record)
                records.append(record)

        best = max(
            class_records,
            key=lambda row: (
                row["f2"],
                row["recall"],
                row["precision"]
            )
        )

        best_config.append(best)

    return best_config, pd.DataFrame(records)


def evaluate(results, settings, name):

    counts = results["counts"]
    labels = results["labels"]

    predictions = np.zeros_like(labels)

    class_results = []

    for c, setting in enumerate(settings):

        i = setting["threshold_index"]
        area = setting["min_area"]

        pred = counts[:, c, i] >= area

        predictions[:, c] = pred

        metrics = binary_metrics(
            pred, labels[:, c]
        )

        tp = results["pixel_tp"][i, c]
        fp = results["pixel_fp"][i, c]
        fn = results["pixel_fn"][i, c]

        pixel_dice = (
            2 * tp / max(2 * tp + fp + fn, 1)
        )

        pixel_iou = (
            tp / max(tp + fp + fn, 1)
        )

        class_results.append({
            "class_id": c + 1,
            "threshold": setting["threshold"],
            "min_area": area,
            "pixel_dice_before_area_filter": pixel_dice,
            "pixel_iou_before_area_filter": pixel_iou,
            **metrics
        })

    defective_true = labels.any(axis=1)
    defective_pred = predictions.any(axis=1)

    overall = binary_metrics(
        defective_pred,
        defective_true
    )

    samples = pd.DataFrame({
        "image_id": results["ids"],
        "actual_defective": defective_true,
        "predicted_defective": defective_pred
    })

    for c in range(4):

        samples[f"actual_class_{c+1}"] = labels[:, c]
        samples[f"predicted_class_{c+1}"] = predictions[:, c]

    samples["outcome"] = np.select(
        [
            defective_true & defective_pred,
            ~defective_true & defective_pred,
            defective_true & ~defective_pred
        ],
        ["TP", "FP", "FN"],
        default="TN"
    )

    print(f"\n=== {name.upper()} ===")

    print(
        pd.DataFrame(class_results)[[
            "class_id", "threshold", "min_area",
            "precision", "recall", "f1", "f2",
            "pixel_dice_before_area_filter"
        ]].to_string(index=False)
    )

    print("\nOverall inspection metrics:")

    print(json.dumps(overall, indent=4))

    return pd.DataFrame(class_results), overall, samples


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument(
        "--config",
        default="configs/baseline_unet.yaml"
    )

    args = parser.parse_args()

    with open(args.config) as file:
        config = yaml.safe_load(file)

    device = torch.device(f"cuda:{args.gpu}")

    root = Path(config["output"]["root"])
    experiment = config["output"]["experiment_name"]

    checkpoint_path = (
        root / "checkpoints" /
        experiment / "model_best.pth"
    )

    output = (
        root / "results" /
        experiment / "industrial_evaluation"
    )

    output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = build_model(
        config["model"],
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device).eval()

    print("GPU:", torch.cuda.get_device_name(device))
    print("Checkpoint epoch:", checkpoint["epoch"])

    # Calibration is performed using validation only.
    validation = collect_predictions(
        model, make_loader(config, "val"), device
    )

    settings, grid = calibrate(validation)

    grid.to_csv(
        output / "calibration_grid.csv",
        index=False
    )

    calibration = {
        "selection_metric": "image_level_f2",
        "calibration_split": "val",
        "thresholds": [
            x["threshold"] for x in settings
        ],
        "min_areas": [
            x["min_area"] for x in settings
        ]
    }

    with open(output / "calibration.json", "w") as file:
        json.dump(calibration, file, indent=4)

    # Freeze calibration before accessing the test set.
    test = collect_predictions(
        model, make_loader(config, "test"), device
    )

    baseline_settings = [
        {
            "threshold_index": int(
                np.argmin(np.abs(THRESHOLDS - 0.5))
            ),
            "threshold": 0.5,
            "min_area": 1
        }
        for _ in range(4)
    ]

    summaries = []

    for split_name, results in [
        ("val", validation),
        ("test", test)
    ]:

        for method, params in [
            ("default", baseline_settings),
            ("calibrated", settings)
        ]:

            name = f"{split_name}_{method}"

            classes, overall, samples = evaluate(
                results, params, name
            )

            classes.to_csv(
                output / f"{name}_by_class.csv",
                index=False
            )

            samples.to_csv(
                output / f"{name}_by_sample.csv",
                index=False
            )

            summaries.append({
                "split": split_name,
                "method": method,
                **overall
            })

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        output / "inspection_summary.csv",
        index=False
    )

    print("\n=== FINAL COMPARISON ===")

    print(summary[[
        "split", "method", "precision",
        "recall", "f1", "f2",
        "false_acceptance_rate",
        "false_rejection_rate"
    ]].to_string(index=False))

    print("\nResults:", output)


if __name__ == "__main__":
    main()
