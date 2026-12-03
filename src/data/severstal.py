"""Multilabel segmentation dataset for Severstal."""

from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from src.data.rle import decode_rle
from src.data.transforms import get_transforms


class SeverstalDataset(Dataset):

    HEIGHT = 256
    WIDTH = 1600
    NUM_CLASSES = 4

    def __init__(
        self,
        data_root,
        split_file,
        training=False
    ):

        self.data_root = Path(data_root)
        self.image_dir = self.data_root / "train_images"

        self.samples = pd.read_csv(split_file)

        self.transform = get_transforms(training)

        annotations = pd.read_csv(
            self.data_root / "train.csv"
        )

        annotations = annotations.dropna(
            subset=["EncodedPixels"]
        )

        selected_ids = set(self.samples["image_id"])

        self.annotations = defaultdict(list)

        for row in annotations.itertuples(index=False):

            if row.ImageId in selected_ids:

                class_id = int(row.ClassId) - 1

                if not 0 <= class_id < self.NUM_CLASSES:
                    raise ValueError("Unexpected defect class")

                self.annotations[row.ImageId].append(
                    (class_id, row.EncodedPixels)
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_id = self.samples.iloc[index]["image_id"]

        image_path = self.image_dir / image_id

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {image_path}"
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        if image.shape[:2] != (self.HEIGHT, self.WIDTH):
            raise ValueError(
                f"Unexpected image dimensions: {image.shape}"
            )

        mask = np.zeros(
            (self.HEIGHT, self.WIDTH, self.NUM_CLASSES),
            dtype=np.uint8
        )

        for class_id, rle in self.annotations[image_id]:

            decoded = decode_rle(
                rle,
                self.HEIGHT,
                self.WIDTH
            )

            mask[:, :, class_id] |= decoded

        transformed = self.transform(
            image=image,
            mask=mask
        )

        image = transformed["image"].float()
        mask = transformed["mask"].float()

        return {
            "image": image,
            "mask": mask,
            "image_id": image_id,

            "labels": (
                mask.amax(dim=(1, 2)) > 0
            ).float()
        }
