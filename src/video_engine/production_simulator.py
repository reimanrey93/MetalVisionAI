"""Industrial production-line inspection simulator."""

import argparse
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.models.inference_engine import MetalVisionEngine


ROOT = Path("/DATA/ralfonso/MetalVisionAI")


def draw_dashboard(image, stats, result):

    height, width = image.shape[:2]

    canvas = np.full(
        (height + 220, width, 3),
        (24, 28, 36),
        dtype=np.uint8
    )

    canvas[90:90 + height] = image

    font = cv2.FONT_HERSHEY_SIMPLEX

    def text(value, x, y, scale=0.65,
             color=(230, 230, 230), thickness=1):

        cv2.putText(
            canvas, str(value), (x, y),
            font, scale, color, thickness,
            cv2.LINE_AA
        )

    green = (80, 220, 110)
    red = (80, 80, 255)
    gray = (155, 165, 180)

    text("METALVISION AI", 25, 35, 1.0,
         thickness=2)

    text(
        "Industrial Visual Inspection | LINE 01",
        25, 65, 0.65, gray
    )

    text(
        "SIMULATED PRODUCTION STREAM",
        width - 490, 35, 0.65, gray
    )

    color = (
        green if result["decision"] == "PASS"
        else red
    )

    text(
        result["decision"],
        width - 200, 70, 1.0, color, 2
    )

    cards = [
        (
            "INSPECTED",
            str(stats["total"]),
            (235, 235, 235)
        ),
        (
            "ACCEPTED",
            str(stats["passed"]),
            green
        ),
        (
            "REJECTED",
            str(stats["rejected"]),
            red
        ),
        (
            "REJECT RATE",
            f'{stats["reject_rate"]:.1f}%',
            (80, 190, 255)
        ),
        (
            "LATENCY",
            f'{result["timing"]["total_ms"]:.1f} ms',
            (235, 235, 235)
        )
    ]

    card_width = width // len(cards)

    top = height + 105
    bottom = height + 200

    for i, (label, value, color) in enumerate(cards):

        x = i * card_width + 10

        cv2.rectangle(
            canvas,
            (x, top),
            (x + card_width - 20, bottom),
            (42, 48, 58),
            -1
        )

        text(label, x + 15, top + 26, 0.60, gray)

        text(
            value,
            x + 15, top + 65,
            1.05, color, 2
        )

    return canvas


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if args.samples <= 0 or args.fps <= 0:
        raise ValueError("Samples and FPS must be positive")

    output = ROOT / "results/production_demo"
    output.mkdir(parents=True, exist_ok=True)

    engine = MetalVisionEngine(
        ROOT / "deployment/metalvision_unet_v1.pth",
        device=f"cuda:{args.gpu}"
    )

    engine.warmup(20)

    manifest = pd.read_csv(
        ROOT / "processed/splits/val.csv"
    )

    samples = manifest.sample(
        n=min(args.samples, len(manifest)),
        random_state=args.seed
    )

    image_dir = (
        ROOT / "datasets/severstal/train_images"
    )

    video_path = output / "metalvision_production_demo.mp4"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (engine.width, engine.height + 220)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot initialize video writer")

    stats = {
        "total": 0,
        "passed": 0,
        "rejected": 0,
        "reject_rate": 0.0
    }

    records = []

    start = time.perf_counter()

    event_path = output / "inspection_events.jsonl"

    try:

        with open(event_path, "w") as events:

            for row in tqdm(
                samples.itertuples(index=False),
                total=len(samples),
                desc="Production inspection"
            ):

                image = cv2.imread(
                    str(image_dir / row.image_id)
                )

                result = engine.predict(image)

                stats["total"] += 1

                if result["decision"] == "PASS":
                    stats["passed"] += 1
                else:
                    stats["rejected"] += 1

                stats["reject_rate"] = (
                    100 * stats["rejected"]
                    / stats["total"]
                )

                event = {
                    "inspection_id": stats["total"],
                    "timestamp": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "image_id": row.image_id,
                    "source": "severstal_validation_replay",
                    "decision": result["decision"],
                    "actual_defective": bool(not row.normal),
                    "defects": result["defects"],
                    "components": result["components"],
                    "timing": result["timing"]
                }

                events.write(
                    json.dumps(event) + "\n"
                )

                records.append({
                    "inspection_id": stats["total"],
                    "image_id": row.image_id,
                    "decision": result["decision"],
                    "actual_defective": bool(not row.normal),
                    "detected_classes":
                        result["detected_classes"],
                    "components":
                        len(result["components"]),
                    **result["timing"]
                })

                frame = draw_dashboard(
                    result["visualization"],
                    stats,
                    result
                )

                writer.write(frame)

    finally:
        writer.release()

    elapsed = time.perf_counter() - start

    df = pd.DataFrame(records)

    df.to_csv(
        output / "inspection_history.csv",
        index=False
    )

    latency = df["total_ms"].to_numpy()

    summary = {
        **stats,
        "elapsed_seconds": elapsed,
        "pipeline_images_per_second":
            stats["total"] / elapsed,
        "mean_latency_ms": float(latency.mean()),
        "p95_latency_ms": float(
            np.percentile(latency, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(latency, 99)
        ),
        "video_playback_fps": args.fps,
        "video_duration_seconds":
            stats["total"] / args.fps,
        "source": "static_image_replay",
        "video_path": str(video_path)
    }

    with open(output / "production_summary.json", "w") as f:

        json.dump(summary, f, indent=4)

    print("\n=== PRODUCTION SUMMARY ===")
    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
