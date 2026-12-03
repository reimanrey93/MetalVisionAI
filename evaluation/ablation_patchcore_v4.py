"""PatchCore scoring ablation on validation only."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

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
from src.anomaly_detection.patchcore import PatchCore


ROOT = Path("/DATA/ralfonso/MetalVisionAI")

EXPERIMENTS = [
    "patchcore_v2b",
    "patchcore_v4a",
    "patchcore_v4b",
    "patchcore_v4c"
]

TOP_K = [0.001, 0.0025, 0.005, 0.01,
         0.02, 0.04, 0.08, 0.10, 0.20]



def load_model(experiment, device):

    checkpoint = (
        ROOT / "checkpoints" / experiment
        / "patchcore_bank.pth"
    )

    artifact = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model = PatchCore(
        embedding_dim=artifact["config"]["embedding_dim"],
        pretrained=False,
        feature_layers=artifact["config"].get(
            "feature_layers", "l23"
        ),
        normalize_embeddings=artifact["config"].get(
            "normalize_embeddings", False
        )
    )

    model.load_state_dict(
        artifact["encoder_state_dict"]
    )

    model.memory_bank = artifact["memory_bank"]

    return model.to(device).eval()


@torch.inference_mode()
def nearest_distances(
    embeddings,
    bank,
    normalize=False,
    query_chunk=1024
):

    b, n, d = embeddings.shape

    queries = embeddings.reshape(-1, d)

    if normalize:
        queries = F.normalize(queries, dim=1)

    results = []

    for chunk in queries.split(query_chunk):

        distance = torch.cdist(
            chunk.float(),
            bank.float(),
            p=2
        )

        results.append(
            distance.min(dim=1).values
        )

    return torch.cat(results).reshape(b, n)


def calculate_metrics(labels, scores):

    precision, recall, thresholds = (
        precision_recall_curve(labels, scores)
    )

    f2 = (
        5 * precision[:-1] * recall[:-1]
        / np.maximum(
            4 * precision[:-1] + recall[:-1],
            1e-12
        )
    )

    best = int(np.argmax(f2))

    threshold = float(thresholds[best])

    predictions = scores >= threshold

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)

    fpr, tpr, _ = roc_curve(labels, scores)

    recall_at_fpr = {
        f"recall_at_fpr_{int(limit * 100)}":
            float(tpr[fpr <= limit].max())
        for limit in [0.05, 0.10, 0.20]
    }

    return {
        **recall_at_fpr,
        "auroc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(
            labels, scores
        ),
        "threshold": threshold,
        "precision": p,
        "recall": r,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "f2": float(f2[best]),
        "accuracy": (tp + tn) / len(labels),
        "false_rejection_rate": fp / max(fp + tn, 1),
        "false_acceptance_rate": fn / max(fn + tp, 1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn)
    }


@torch.inference_mode()
def evaluate_experiment(
    experiment,
    loader,
    device
):

    model = load_model(experiment, device)

    banks = {
        "euclidean": model.memory_bank.float(),
        "normalized_l2": F.normalize(
            model.memory_bank.float(),
            dim=1
        )
    }

    all_scores = {
        (metric, k): []
        for metric in banks
        for k in TOP_K
    }

    labels = []
    image_ids = []

    started = time.perf_counter()

    for batch in tqdm(loader, desc=experiment):

        images = batch["image"].to(
            device, non_blocking=True
        )

        features, _ = model.extract_features(images)

        for metric, bank in banks.items():

            distances = nearest_distances(
                features,
                bank,
                normalize=(metric == "normalized_l2")
            )

            n_patches = distances.shape[1]

            max_k = max(
                1, round(max(TOP_K) * n_patches)
            )

            top = distances.topk(
                max_k, dim=1
            ).values

            for k in TOP_K:

                count = max(
                    1, round(k * n_patches)
                )

                score = top[:, :count].mean(dim=1)

                all_scores[(metric, k)].append(
                    score.cpu().numpy()
                )

        labels.extend(
            (batch["labels"].sum(dim=1) > 0)
            .numpy()
            .astype(int)
        )

        image_ids.extend(batch["image_id"])

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - started

    labels = np.asarray(labels)

    records = []

    predictions = pd.DataFrame({
        "image_id": image_ids,
        "actual_defective": labels
    })

    for (metric, k), chunks in all_scores.items():

        scores = np.concatenate(chunks)

        predictions[f"{metric}_top{k}"] = scores

        metrics = calculate_metrics(
            labels,
            scores
        )

        records.append({
            "experiment": experiment,
            "distance": metric,
            "top_fraction": k,
            **metrics,
            "ablation_seconds": elapsed
        })

    return records, predictions


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpu",
        type=int,
        default=0
    )

    parser.add_argument(
        "--experiments",
        nargs="+",
        default=EXPERIMENTS
    )

    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")

    torch.cuda.set_device(device)

    output = ROOT / "results/patchcore_v4_ablation"

    output.mkdir(parents=True, exist_ok=True)

    dataset = SeverstalDataset(
        ROOT / "datasets/severstal",
        ROOT / "processed/splits/val.csv",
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

    for experiment in args.experiments:

        results, predictions = evaluate_experiment(
            experiment,
            loader,
            device
        )

        records.extend(results)

        predictions.to_csv(
            output / f"{experiment}_scores.csv",
            index=False
        )

        torch.cuda.empty_cache()

    summary = pd.DataFrame(records)

    summary = summary.sort_values(
        ["auroc", "average_precision"],
        ascending=False
    )

    summary.to_csv(
        output / "scoring_ablation.csv",
        index=False
    )

    columns = [
        "experiment",
        "distance",
        "top_fraction",
        "auroc",
        "average_precision",
        "f1",
        "recall",
        "false_rejection_rate",
        "recall_at_fpr_5",
        "recall_at_fpr_10",
        "recall_at_fpr_20"
    ]

    print("\n=== ALL CONFIGURATIONS ===")

    print(
        summary[columns].to_string(index=False)
    )

    print("\n=== TOP 10 CONFIGURATIONS ===")

    print(
        summary[columns].head(10).to_string(index=False)
    )

    print("\nResults:", output)


if __name__ == "__main__":
    main()
