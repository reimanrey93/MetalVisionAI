"""Fit PatchCore on normal Severstal training images."""

import argparse
import json
import time
from pathlib import Path

import torch

from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.severstal import SeverstalDataset
from src.anomaly_detection.patchcore import PatchCore


ROOT = Path("/DATA/ralfonso/MetalVisionAI")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--bank-size", type=int, default=4096)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--experiment",
        type=str,
        default="patchcore_wrn50_baseline_v1"
    )

    parser.add_argument(
        "--feature-layers",
        choices=["l12", "l23"],
        default="l23"
    )

    parser.add_argument(
        "--normalize-embeddings",
        action="store_true"
    )

    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    torch.manual_seed(args.seed)

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    experiment = args.experiment

    if args.max_images is not None:
        experiment += "_smoke"

    output = ROOT / "checkpoints" / experiment
    output.mkdir(parents=True, exist_ok=True)

    destination = output / "patchcore_bank.pth"

    if destination.exists():
        raise FileExistsError(destination)

    dataset = SeverstalDataset(
        ROOT / "datasets/severstal",
        ROOT / "processed/splits/train.csv",
        training=False
    )

    normal_indices = dataset.samples.index[
        dataset.samples["normal"] == 1
    ].tolist()

    if args.max_images is not None:

        permutation = torch.randperm(
            len(normal_indices),
            generator=generator
        ).tolist()

        normal_indices = [
            normal_indices[i]
            for i in permutation[:args.max_images]
        ]

    normal_dataset = Subset(
        dataset,
        normal_indices
    )

    loader = DataLoader(
        normal_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = PatchCore(
        embedding_dim=args.embedding_dim,
        pretrained=True,
        seed=args.seed,
        feature_layers=args.feature_layers,
        normalize_embeddings=args.normalize_embeddings
    ).to(device).eval()

    print("\n=== PATCHCORE CONFIGURATION ===")
    print("GPU:", torch.cuda.get_device_name(device))
    print("Normal training images:", len(normal_dataset))
    print("Embedding dimension:", args.embedding_dim)
    print("Patches per image:", args.patches_per_image)
    print("Target bank size:", args.bank_size)

    torch.cuda.reset_peak_memory_stats(device)

    candidates = []

    start = time.perf_counter()

    with torch.inference_mode():

        for batch in tqdm(
            loader,
            desc="Extracting normal features"
        ):

            assert batch["labels"].sum().item() == 0

            images = batch["image"].to(
                device, non_blocking=True
            )

            features, spatial_shape = (
                model.extract_features(images)
            )

            b, n, d = features.shape

            for i in range(b):

                indices = torch.randperm(
                    n,
                    generator=generator
                )[:args.patches_per_image].to(device)

                sampled = features[i].index_select(
                    0, indices
                )

                candidates.append(
                    sampled.cpu()
                )

    candidate_bank = torch.cat(
        candidates, dim=0
    )

    del candidates

    print("Feature grid:", spatial_shape)
    print("Candidate bank:", candidate_bank.shape)

    model.fit_coreset(
        candidate_bank,
        bank_size=args.bank_size,
        seed=args.seed
    )

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    summary = {
        "experiment": experiment,
        "backbone": "wide_resnet50_2",
        "layers": (
            ["layer1", "layer2"]
            if args.feature_layers == "l12"
            else ["layer2", "layer3"]
        ),
        "feature_layers": args.feature_layers,
        "normalize_embeddings": args.normalize_embeddings,
        "normal_training_images": len(normal_dataset),
        "candidate_embeddings": len(candidate_bank),
        "memory_bank_size": len(model.memory_bank),
        "embedding_dim": args.embedding_dim,
        "patches_per_image": args.patches_per_image,
        "feature_grid": list(spatial_shape),
        "seed": args.seed,
        "fit_seconds": elapsed,
        "peak_gpu_memory_mb": (
            torch.cuda.max_memory_allocated(device)
            / 1024**2
        ),
        "smoke_test": args.max_images is not None
    }

    torch.save({
        "encoder_state_dict": {
            k: v.cpu()
            for k, v in model.state_dict().items()
        },
        "memory_bank": model.memory_bank.cpu(),
        "config": summary
    }, destination)

    with open(output / "fit_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n=== PATCHCORE FIT FINISHED ===")
    print(json.dumps(summary, indent=4))
    print("Artifact:", destination)


if __name__ == "__main__":
    main()
