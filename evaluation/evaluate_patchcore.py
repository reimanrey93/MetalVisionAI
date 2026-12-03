"""Calibrate and evaluate PatchCore anomaly detection."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    roc_curve
)

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.severstal import SeverstalDataset

from src.anomaly_detection.patchcore import (
    PatchCore,
    visualize_anomaly
)


ROOT = Path("/DATA/ralfonso/MetalVisionAI")
EXPERIMENT = "patchcore_wrn50_baseline_v1"


def load_model(device, checkpoint_path):

    artifact = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model = PatchCore(
        embedding_dim=artifact["config"]["embedding_dim"],
        pretrained=False
    )

    model.load_state_dict(
        artifact["encoder_state_dict"]
    )

    model.memory_bank = artifact["memory_bank"]

    return model.to(device).eval()


@torch.inference_mode()
def collect_scores(model, split, device):

    dataset = SeverstalDataset(
        ROOT / "datasets/severstal",
        ROOT / f"processed/splits/{split}.csv",
        training=False
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    records = []

    torch.cuda.synchronize(device)

    started = time.perf_counter()

    for batch in tqdm(
        loader, desc=f"Scoring {split}"
    ):

        images = batch["image"].to(
            device, non_blocking=True
        )

        scores, _ = model.predict(images)

        scores = scores.cpu().numpy()

        labels = (
            batch["labels"].sum(dim=1) > 0
        ).numpy()

        for image_id, score, label in zip(
            batch["image_id"], scores, labels
        ):

            records.append({
                "image_id": image_id,
                "anomaly_score": float(score),
                "actual_defective": int(label)
            })

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started

    print(
        f"{split} throughput:",
        len(records) / elapsed,
        "images/sec"
    )

    return pd.DataFrame(records)


def calibrate(validation):

    y = validation["actual_defective"].to_numpy()
    scores = validation["anomaly_score"].to_numpy()

    precision, recall, thresholds = (
        precision_recall_curve(y, scores)
    )

    f2 = (
        5 * precision[:-1] * recall[:-1]
        / np.maximum(
            4 * precision[:-1] + recall[:-1],
            1e-12
        )
    )

    index = int(np.argmax(f2))

    return float(thresholds[index])


def evaluate(frame, threshold):

    y = frame["actual_defective"].to_numpy()

    scores = frame["anomaly_score"].to_numpy()

    predictions = (
        scores >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y,
        predictions,
        labels=[0, 1]
    ).ravel()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    metrics = {
        "auroc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(
            2 * precision * recall /
            max(precision + recall, 1e-12)
        ),
        "f2": float(
            5 * precision * recall /
            max(4 * precision + recall, 1e-12)
        ),
        "accuracy": float(
            (tp + tn) / len(y)
        ),
        "false_acceptance_rate": float(
            fn / max(tp + fn, 1)
        ),
        "false_rejection_rate": float(
            fp / max(tn + fp, 1)
        )
    }

    frame["predicted_defective"] = predictions

    frame["outcome"] = np.select(
        [
            (y == 1) & (predictions == 1),
            (y == 0) & (predictions == 1),
            (y == 1) & (predictions == 0)
        ],
        ["TP", "FP", "FN"],
        default="TN"
    )

    return metrics


@torch.inference_mode()
def generate_examples(
    model, frame, threshold, output, device
):

    from src.data.transforms import get_transforms

    transform = get_transforms(training=False)

    image_dir = ROOT / "datasets/severstal/train_images"

    output.mkdir(parents=True, exist_ok=True)

    for outcome in ["TP", "TN", "FP", "FN"]:

        subset = frame[
            frame["outcome"] == outcome
        ]

        if subset.empty:
            continue

        subset = subset.sample(
            n=min(5, len(subset)),
            random_state=42
        )

        for row in subset.itertuples(index=False):

            image = cv2.imread(
                str(image_dir / row.image_id)
            )

            rgb = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            dummy_mask = np.zeros(
                image.shape[:2],
                dtype=np.uint8
            )

            tensor = transform(
                image=rgb,
                mask=dummy_mask
            )["image"].float()

            tensor = tensor.unsqueeze(0).to(device)

            score, anomaly_map = model.predict(tensor)

            score = float(score.item())

            heatmap, overlay = visualize_anomaly(
                image,
                anomaly_map[0].cpu().numpy(),
                threshold
            )

            combined = np.vstack([
                image,
                heatmap,
                overlay
            ])

            decision = (
                "REJECT" if score >= threshold
                else "PASS"
            )

            cv2.putText(
                combined,
                f"{outcome} | {decision} | Score: {score:.3f}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )

            cv2.imwrite(
                str(output / f"{outcome}_{row.image_id}"),
                combined
            )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)

    parser.add_argument(
        "--experiment",
        type=str,
        default=EXPERIMENT
    )

    parser.add_argument(
        "--validation-only",
        action="store_true"
    )

    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    output = ROOT / "results" / args.experiment

    output.mkdir(parents=True, exist_ok=True)

    checkpoint = (
        ROOT / "checkpoints" / args.experiment /
        "patchcore_bank.pth"
    )

    model = load_model(device, checkpoint)

    validation = collect_scores(
        model, "val", device
    )

    threshold = calibrate(validation)

    calibration = {
        "threshold": threshold,
        "selection_metric": "image_level_f2",
        "calibration_split": "val"
    }

    with open(output / "calibration.json", "w") as f:
        json.dump(calibration, f, indent=4)

    # No threshold adjustment after accessing test.
    splits = [("val", validation)]

    if not args.validation_only:
        test = collect_scores(
            model, "test", device
        )
        splits.append(("test", test))

    summaries = []

    for name, frame in splits:

        metrics = evaluate(frame, threshold)

        summaries.append({
            "split": name,
            **metrics
        })

        frame.to_csv(
            output / f"{name}_predictions.csv",
            index=False
        )

        fpr, tpr, _ = roc_curve(
            frame["actual_defective"],
            frame["anomaly_score"]
        )

        pd.DataFrame({
            "fpr": fpr,
            "tpr": tpr
        }).to_csv(
            output / f"{name}_roc_curve.csv",
            index=False
        )

        print(f"\n=== {name.upper()} ===")
        print(json.dumps(metrics, indent=4))

    pd.DataFrame(summaries).to_csv(
        output / "evaluation_summary.csv",
        index=False
    )

    generate_examples(
        model,
        validation,
        threshold,
        output / "examples",
        device
    )

    print("\nResults:", output)


if __name__ == "__main__":
    main()
