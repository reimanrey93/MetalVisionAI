from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import Counter

# =====================================================
# CONFIGURATION
# =====================================================

DATA_ROOT = Path(
    "/DATA/ralfonso/MetalVisionAI/datasets/severstal"
)

OUTPUT_DIR = Path(
    "/DATA/ralfonso/MetalVisionAI/results/dataset_audit"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HEIGHT = 256
WIDTH = 1600
CLASSES = [1, 2, 3, 4]
SEED = 42

COLORS = {
    1: (255, 60, 60),
    2: (60, 255, 60),
    3: (60, 140, 255),
    4: (255, 220, 60),
}

# =====================================================
# RLE DECODING
# =====================================================

def decode_rle(rle, height=HEIGHT, width=WIDTH):

    mask = np.zeros(height * width, dtype=np.uint8)

    if pd.isna(rle) or not str(rle).strip():
        return mask.reshape((height, width), order="F")

    values = np.asarray(
        str(rle).split(), dtype=np.int64
    )

    if len(values) % 2 != 0:
        raise ValueError("Invalid RLE length")

    starts = values[0::2] - 1
    lengths = values[1::2]
    ends = starts + lengths

    if (
        np.any(starts < 0)
        or np.any(lengths <= 0)
        or np.any(ends > height * width)
        or np.any(starts[1:] < ends[:-1])
    ):
        raise ValueError("Invalid RLE coordinates")

    for start, end in zip(starts, ends):
        mask[start:end] = 1

    return mask.reshape(
        (height, width), order="F"
    )


# =====================================================
# LOAD DATA
# =====================================================

train_dir = DATA_ROOT / "train_images"
test_dir = DATA_ROOT / "test_images"

train_files = sorted(train_dir.glob("*.jpg"))
test_files = sorted(test_dir.glob("*.jpg"))

annotations = pd.read_csv(DATA_ROOT / "train.csv")

annotations = annotations.dropna(
    subset=["EncodedPixels"]
).copy()

annotations = annotations[
    annotations["EncodedPixels"].str.strip().ne("")
]

train_names = {p.name for p in train_files}
annotated_names = set(annotations["ImageId"])

missing_files = annotated_names - train_names

normal_names = train_names - annotated_names

print("\n=== DATASET INVENTORY ===")
print("Train images:", len(train_files))
print("Test images:", len(test_files))
print("Annotation rows:", len(annotations))
print("Normal images:", len(normal_names))
print("Defective images:", len(annotated_names & train_names))
print("Missing annotated files:", len(missing_files))

# =====================================================
# CLASS DISTRIBUTION
# =====================================================

class_counts = (
    annotations.groupby("ClassId")["ImageId"]
    .nunique()
    .reindex(CLASSES, fill_value=0)
)

defects_per_image = (
    annotations.groupby("ImageId")["ClassId"]
    .nunique()
)

print("\n=== CLASS DISTRIBUTION ===")
print(class_counts)

print("\n=== DEFECT CLASSES PER IMAGE ===")
print(defects_per_image.value_counts().sort_index())

class_counts.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    header=["image_count"]
)

# =====================================================
# IMAGE INTEGRITY
# =====================================================

dimensions = Counter()
corrupted = []

for path in tqdm(train_files + test_files,
                 desc="Checking images"):

    image = cv2.imread(
        str(path), cv2.IMREAD_COLOR
    )

    if image is None:
        corrupted.append(str(path))
        continue

    dimensions[tuple(image.shape)] += 1

print("\n=== IMAGE DIMENSIONS ===")
print(dict(dimensions))

print("Corrupted images:", len(corrupted))

# =====================================================
# MASK STATISTICS
# =====================================================

records = []
invalid_annotations = []

for row in tqdm(
    annotations.itertuples(index=False),
    total=len(annotations),
    desc="Analyzing masks"
):

    try:

        mask = decode_rle(row.EncodedPixels)

        area = int(mask.sum())

        records.append({
            "image_id": row.ImageId,
            "class_id": int(row.ClassId),
            "defect_pixels": area,
            "defect_percentage":
                100 * area / (HEIGHT * WIDTH)
        })

    except Exception as exc:

        invalid_annotations.append({
            "image_id": row.ImageId,
            "class_id": int(row.ClassId),
            "error": str(exc)
        })

stats = pd.DataFrame(records)

stats.to_csv(
    OUTPUT_DIR / "mask_statistics.csv",
    index=False
)

print("\n=== DEFECT AREA STATISTICS ===")

area_summary = (
    stats.groupby("class_id")["defect_percentage"]
    .agg(["count", "min", "median", "mean", "max"])
)

print(area_summary)

area_summary.to_csv(
    OUTPUT_DIR / "defect_area_summary.csv"
)

# =====================================================
# DISTRIBUTION PLOTS
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

axes[0].bar(
    ["Normal", "Defective"],
    [len(normal_names),
     len(annotated_names & train_names)],
    color=["seagreen", "firebrick"]
)

axes[0].set_title("Normal vs defective images")
axes[0].set_ylabel("Image count")

axes[1].bar(
    [str(c) for c in CLASSES],
    class_counts.values,
    color="steelblue"
)

axes[1].set_title("Defect class distribution")
axes[1].set_xlabel("Class")
axes[1].set_ylabel("Image count")

data = [
    stats.loc[
        stats["class_id"] == c,
        "defect_percentage"
    ].to_numpy()
    for c in CLASSES
]

axes[2].boxplot(
    data,
    tick_labels=[str(c) for c in CLASSES],
    showfliers=False
)

axes[2].set_title("Defect surface coverage")
axes[2].set_xlabel("Class")
axes[2].set_ylabel("Image area (%)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "dataset_distribution.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# MASK VISUALIZATION
# =====================================================

for class_id in CLASSES:

    subset = annotations[
        annotations["ClassId"] == class_id
    ].drop_duplicates("ImageId")

    if subset.empty:
        continue

    samples = subset.sample(
        n=min(5, len(subset)),
        random_state=SEED
    )

    fig, axes = plt.subplots(
        len(samples), 2,
        figsize=(16, 2.2 * len(samples)),
        squeeze=False
    )

    for i, row in enumerate(
        samples.itertuples(index=False)
    ):

        image = cv2.imread(
            str(train_dir / row.ImageId)
        )

        if image is None:
            continue

        if image.shape[:2] != (HEIGHT, WIDTH):
            continue

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        overlay = image.copy()

        image_annotations = annotations[
            annotations["ImageId"] == row.ImageId
        ]

        for ann in image_annotations.itertuples(
            index=False
        ):

            mask = decode_rle(ann.EncodedPixels)

            color = np.array(
                COLORS[int(ann.ClassId)]
            )

            valid = mask.astype(bool)

            overlay[valid] = (
                0.45 * image[valid] +
                0.55 * color
            ).astype(np.uint8)

        axes[i, 0].imshow(image)
        axes[i, 0].set_title(row.ImageId)

        axes[i, 1].imshow(overlay)
        axes[i, 1].set_title("Defect annotation")

        axes[i, 0].axis("off")
        axes[i, 1].axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR /
        f"class_{class_id}_examples.png",
        dpi=180,
        bbox_inches="tight"
    )

    plt.close()

# =====================================================
# SAVE AUDIT
# =====================================================

summary = {
    "train_images": len(train_files),
    "test_images": len(test_files),
    "normal_images": len(normal_names),
    "defective_images": len(
        annotated_names & train_names
    ),
    "annotation_rows": len(annotations),
    "class_distribution": {
        str(k): int(v)
        for k, v in class_counts.items()
    },
    "image_dimensions": {
        str(k): v
        for k, v in dimensions.items()
    },
    "missing_files": sorted(missing_files),
    "corrupted_images": corrupted,
    "invalid_annotations": invalid_annotations,
    "unexpected_classes": sorted(
        set(annotations["ClassId"]) - set(CLASSES)
    )
}

with open(
    OUTPUT_DIR / "dataset_summary.json", "w"
) as file:

    json.dump(summary, file, indent=4)

print("\n=== AUDIT COMPLETED ===")
print(json.dumps(summary, indent=4))
print("\nResults saved to:", OUTPUT_DIR)

