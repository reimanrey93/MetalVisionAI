from pathlib import Path
import json

import numpy as np
import pandas as pd

from iterstrat.ml_stratifiers import (
    MultilabelStratifiedShuffleSplit
)

# =====================================================
# CONFIGURATION
# =====================================================

DATA_ROOT = Path(
    "/DATA/ralfonso/MetalVisionAI/datasets/severstal"
)

OUTPUT_DIR = Path(
    "/DATA/ralfonso/MetalVisionAI/processed/splits"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASSES = [1, 2, 3, 4]

# =====================================================
# LOAD INVENTORY
# =====================================================

images = sorted(
    p.name for p in
    (DATA_ROOT / "train_images").glob("*.jpg")
)

annotations = pd.read_csv(
    DATA_ROOT / "train.csv"
)

annotations = annotations.dropna(
    subset=["EncodedPixels"]
).copy()

annotations = annotations[
    annotations["EncodedPixels"].str.strip().ne("")
]

assert len(images) == 12568

assert set(annotations["ImageId"]).issubset(
    set(images)
)

assert set(annotations["ClassId"]).issubset(
    set(CLASSES)
)

# =====================================================
# MULTILABEL REPRESENTATION
# =====================================================

labels = pd.DataFrame(
    {"image_id": images}
)

for class_id in CLASSES:

    positives = set(
        annotations.loc[
            annotations["ClassId"] == class_id,
            "ImageId"
        ]
    )

    labels[f"class_{class_id}"] = (
        labels["image_id"]
        .isin(positives)
        .astype(int)
    )

class_columns = [
    f"class_{c}" for c in CLASSES
]

labels["normal"] = (
    labels[class_columns].sum(axis=1) == 0
).astype(int)

labels["num_classes"] = (
    labels[class_columns].sum(axis=1)
)

stratify_columns = class_columns + ["normal"]

X = np.arange(len(labels)).reshape(-1, 1)
Y = labels[stratify_columns].to_numpy()

# =====================================================
# TRAIN 70% / REMAINING 30%
# =====================================================

splitter = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=SEED
)

train_idx, remaining_idx = next(
    splitter.split(X, Y)
)

# =====================================================
# VALIDATION 15% / TEST 15%
# =====================================================

splitter = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=SEED
)

val_local, test_local = next(
    splitter.split(
        X[remaining_idx],
        Y[remaining_idx]
    )
)

val_idx = remaining_idx[val_local]
test_idx = remaining_idx[test_local]

splits = {
    "train": labels.iloc[train_idx].copy(),
    "val": labels.iloc[val_idx].copy(),
    "test": labels.iloc[test_idx].copy(),
}

# =====================================================
# DATA LEAKAGE CHECK
# =====================================================

train_ids = set(splits["train"]["image_id"])
val_ids = set(splits["val"]["image_id"])
test_ids = set(splits["test"]["image_id"])

assert not train_ids.intersection(val_ids)
assert not train_ids.intersection(test_ids)
assert not val_ids.intersection(test_ids)

assert train_ids | val_ids | test_ids == set(images)

print("\nData leakage check: PASSED")
print("All source images included: PASSED")

# =====================================================
# SAVE SPLITS
# =====================================================

summary = []

for name, frame in splits.items():

    frame = frame.sort_values("image_id")

    frame["split"] = name

    frame.to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

    record = {
        "split": name,
        "images": len(frame),
        "percentage": round(
            100 * len(frame) / len(labels), 2
        ),
        "normal": int(frame["normal"].sum()),
        "defective": int(
            (frame["normal"] == 0).sum()
        ),
    }

    for column in class_columns:
        record[column] = int(frame[column].sum())

    summary.append(record)

# =====================================================
# SAVE GLOBAL MANIFEST
# =====================================================

manifest = pd.concat(
    [
        frame.assign(split=name)
        for name, frame in splits.items()
    ],
    ignore_index=True
)

manifest = manifest.sort_values("image_id")

manifest.to_csv(
    OUTPUT_DIR / "all_splits.csv",
    index=False
)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "split_summary.csv",
    index=False
)

config = {
    "seed": SEED,
    "strategy": "iterative_multilabel_stratification",
    "target_ratios": {
        "train": 0.70,
        "val": 0.15,
        "test": 0.15
    },
    "total_images": len(labels),
    "official_test_used": False,
    "splits": summary
}

with open(
    OUTPUT_DIR / "split_config.json", "w"
) as file:

    json.dump(config, file, indent=4)

print("\n=== SPLIT SUMMARY ===\n")
print(summary_df.to_string(index=False))

print("\nFiles saved to:", OUTPUT_DIR)

