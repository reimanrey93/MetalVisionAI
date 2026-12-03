"""Benchmark and visualize the industrial inference engine."""

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.models.inference_engine import MetalVisionEngine

ROOT = Path("/DATA/ralfonso/MetalVisionAI")

MODEL_PATH = (
    ROOT / "deployment" / "metalvision_unet_v1.pth"
)

IMAGE_DIR = (
    ROOT / "datasets/severstal/train_images"
)

OUTPUT = ROOT / "results/inference_demo"
OUTPUT.mkdir(parents=True, exist_ok=True)

engine = MetalVisionEngine(
    MODEL_PATH, device="cuda:0"
)

print("Warming up model...")
engine.warmup(20)

manifest = pd.read_csv(
    ROOT / "processed/splits/val.csv"
)

samples = manifest.sample(
    n=100, random_state=42
)

records = []
saved = {"PASS": 0, "REJECT": 0}

for row in tqdm(
    samples.itertuples(index=False),
    total=len(samples),
    desc="Inspecting"
):

    image = cv2.imread(
        str(IMAGE_DIR / row.image_id)
    )

    result = engine.predict(image)

    record = {
        "image_id": row.image_id,
        "actual_defective": bool(not row.normal),
        "decision": result["decision"],
        "defect_classes": result["detected_classes"],
        "components": len(result["components"]),
        **result["timing"]
    }

    records.append(record)

    decision = result["decision"]

    if saved[decision] < 10:

        cv2.imwrite(
            str(
                OUTPUT /
                f"{decision}_{row.image_id}"
            ),
            result["visualization"]
        )

        saved[decision] += 1

df = pd.DataFrame(records)

df.to_csv(
    OUTPUT / "inference_benchmark.csv",
    index=False
)

latency = df["total_ms"].to_numpy()

summary = {
    "samples": len(df),
    "device": str(engine.device),
    "mean_latency_ms": float(latency.mean()),
    "p50_latency_ms": float(np.percentile(latency, 50)),
    "p95_latency_ms": float(np.percentile(latency, 95)),
    "p99_latency_ms": float(np.percentile(latency, 99)),
    "sequential_throughput": float(1000 / latency.mean()),
    "mean_preprocess_ms": float(df["preprocess_ms"].mean()),
    "mean_inference_ms": float(df["inference_ms"].mean()),
    "mean_postprocess_ms": float(df["postprocess_ms"].mean()),
    "pass": int((df["decision"] == "PASS").sum()),
    "reject": int((df["decision"] == "REJECT").sum())
}

with open(OUTPUT / "benchmark.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n=== INFERENCE BENCHMARK ===")
print(json.dumps(summary, indent=4))
print("\nVisualizations:", OUTPUT)
