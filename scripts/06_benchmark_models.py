"""Comparative industrial inference benchmark."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from src.models.inference_engine import MetalVisionEngine


ROOT = Path("/DATA/ralfonso/MetalVisionAI")

MODELS = ["unet", "segformer"]


def benchmark(model_id, samples, device, output):

    torch.cuda.empty_cache()

    engine = MetalVisionEngine(
        ROOT / "deployment" /
        f"metalvision_{model_id}_v1.pth",
        device=device
    )

    engine.warmup(30)

    torch.cuda.reset_peak_memory_stats(device)

    records = []

    for row in tqdm(
        samples.itertuples(index=False),
        total=len(samples),
        desc=model_id
    ):

        image = cv2.imread(
            str(
                ROOT / "datasets/severstal/train_images" /
                row.image_id
            )
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read {row.image_id}"
            )

        result = engine.predict(image)

        records.append({
            "model_id": model_id,
            "image_id": row.image_id,
            "actual_defective": not bool(row.normal),
            "decision": result["decision"],
            "detected_classes": result["detected_classes"],
            "components": len(result["components"]),
            **result["timing"]
        })

    df = pd.DataFrame(records)

    df.to_csv(
        output / f"{model_id}_benchmark.csv",
        index=False
    )

    latency = df["total_ms"].to_numpy()

    summary = {
        "model": model_id,
        "parameters": sum(
            p.numel()
            for p in engine.model.parameters()
        ),
        "samples": len(df),
        "batch_size": 1,
        "gpu": torch.cuda.get_device_name(device),
        "mixed_precision": engine.use_amp,

        "mean_preprocess_ms":
            float(df["preprocess_ms"].mean()),

        "mean_inference_ms":
            float(df["inference_ms"].mean()),

        "mean_postprocess_ms":
            float(df["postprocess_ms"].mean()),

        "mean_total_ms": float(latency.mean()),
        "std_total_ms": float(latency.std()),

        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
        "p99_ms": float(np.percentile(latency, 99)),

        "throughput_images_per_second":
            float(1000 * len(df) / latency.sum()),

        "peak_gpu_memory_mib":
            torch.cuda.max_memory_allocated(device)
            / 1024**2
    }

    del engine

    torch.cuda.empty_cache()

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--samples", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    assert torch.cuda.is_available(), "CUDA unavailable"

    device = torch.device(f"cuda:{args.gpu}")

    torch.cuda.set_device(device)
    torch.cuda.init()

    # Initialize CUDA allocator before memory measurements.
    dummy = torch.zeros(1, device=device)
    del dummy

    output = ROOT / "results/multimodel_benchmark"
    output.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(
        ROOT / "processed/splits/val.csv"
    )

    samples = manifest.sample(
        n=min(args.samples, len(manifest)),
        random_state=args.seed
    ).reset_index(drop=True)

    samples[["image_id"]].to_csv(
        output / "benchmark_samples.csv",
        index=False
    )

    summaries = []

    for model_id in MODELS:

        result = benchmark(
            model_id,
            samples,
            device,
            output
        )

        summaries.append(result)

        print(f"\n=== {model_id.upper()} ===")
        print(json.dumps(result, indent=4))

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        output / "benchmark_summary.csv",
        index=False
    )

    columns = [
        "model",
        "mean_preprocess_ms",
        "mean_inference_ms",
        "mean_postprocess_ms",
        "mean_total_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_images_per_second",
        "peak_gpu_memory_mib"
    ]

    print("\n=== MODEL BENCHMARK ===\n")

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\nResults:", output)


if __name__ == "__main__":
    main()
