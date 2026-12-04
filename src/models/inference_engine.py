"""Reusable industrial segmentation inference engine."""

import time

import cv2
import numpy as np
import torch

from src.models.factory import build_model
from src.analytics.inspection import inspect_probabilities


class MetalVisionEngine:

    COLORS = [
        (40, 40, 255),
        (40, 220, 40),
        (255, 120, 40),
        (40, 220, 255)
    ]

    def __init__(self, model_path, device=None):

        self.device = torch.device(
            device or (
                "cuda:0" if torch.cuda.is_available()
                else "cpu"
            )
        )

        artifact = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        self.height = artifact["height"]
        self.width = artifact["width"]

        self.thresholds = artifact["calibration"]["thresholds"]
        self.min_areas = artifact["calibration"]["min_areas"]

        self.model_config = dict(
            artifact["model_config"]
        )

        # Backward compatibility with the original
        # U-Net deployment artifact.
        self.model_config.setdefault(
            "architecture", "unet"
        )

        self.model_id = artifact.get(
            "model_id",
            self.model_config["architecture"].lower()
        )

        self.experiment = artifact.get(
            "experiment",
            "unet_resnet34_baseline_v1"
            if self.model_id == "unet"
            else None
        )

        self.best_epoch = artifact.get("best_epoch")

        self.best_validation_dice = artifact.get(
            "best_validation_dice"
        )

        self.model = build_model(
            self.model_config,
            pretrained=False
        )

        self.model.load_state_dict(
            artifact["model_state_dict"]
        )

        self.model.to(self.device).eval()

        self.use_amp = self.device.type == "cuda"

        self.mean = np.array(
            [0.485, 0.456, 0.406],
            dtype=np.float32
        )

        self.std = np.array(
            [0.229, 0.224, 0.225],
            dtype=np.float32
        )

    def synchronize(self):

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def preprocess(self, image):

        if image is None:
            raise ValueError("Invalid input image")

        if image.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected image shape "
                f"({self.height}, {self.width}, 3), "
                f"received {image.shape}"
            )

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        rgb = rgb.astype(np.float32) / 255.0
        rgb = (rgb - self.mean) / self.std

        tensor = torch.from_numpy(
            np.ascontiguousarray(
                rgb.transpose(2, 0, 1)
            )
        )

        return tensor.unsqueeze(0).to(self.device)

    @torch.inference_mode()
    def predict(self, image):

        self.synchronize()
        start = time.perf_counter()

        tensor = self.preprocess(image)

        self.synchronize()
        preprocessed = time.perf_counter()

        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_amp
        ):
            logits = self.model(tensor)

        probabilities = (
            torch.sigmoid(logits.float())
            .squeeze(0)
            .cpu()
            .numpy()
        )

        self.synchronize()
        inferred = time.perf_counter()

        result = inspect_probabilities(
            probabilities,
            self.thresholds,
            self.min_areas
        )

        result["components"] = self.extract_components(
            result["masks"]
        )

        result["visualization"] = self.visualize(
            image, result
        )

        finished = time.perf_counter()

        result["timing"] = {
            "preprocess_ms":
                (preprocessed - start) * 1000,
            "inference_ms":
                (inferred - preprocessed) * 1000,
            "postprocess_ms":
                (finished - inferred) * 1000,
            "total_ms":
                (finished - start) * 1000
        }

        return result

    def extract_components(self, masks):

        components = []

        for class_idx, mask in enumerate(masks):

            count, _, stats, _ = (
                cv2.connectedComponentsWithStats(
                    np.ascontiguousarray(
                        mask.astype(np.uint8)
                    ),
                    connectivity=8
                )
            )

            for i in range(1, count):

                x, y, w, h, area = stats[i]

                components.append({
                    "class_id": class_idx + 1,
                    "bbox": [
                        int(x), int(y), int(w), int(h)
                    ],
                    "area_pixels": int(area)
                })

        return components

    def visualize(self, image, result):

        overlay = image.copy()

        for c, mask in enumerate(result["masks"]):

            valid = mask.astype(bool)

            overlay[valid] = (
                0.45 * image[valid] +
                0.55 * np.array(self.COLORS[c])
            ).astype(np.uint8)

        for component in result["components"]:

            x, y, w, h = component["bbox"]
            c = component["class_id"] - 1

            if component["area_pixels"] < 16:
                continue

            cv2.rectangle(
                overlay,
                (x, y),
                (x + w - 1, y + h - 1),
                self.COLORS[c],
                2
            )

            cv2.putText(
                overlay,
                f"C{c+1}",
                (x, max(y - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                self.COLORS[c],
                1
            )

        color = (
            (30, 220, 30)
            if result["decision"] == "PASS"
            else (30, 30, 255)
        )

        cv2.rectangle(
            overlay, (0, 0), (190, 36),
            (20, 20, 20), -1
        )

        cv2.putText(
            overlay,
            result["decision"],
            (10, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        return overlay

    def warmup(self, iterations=10):

        image = np.zeros(
            (self.height, self.width, 3),
            dtype=np.uint8
        )

        for _ in range(iterations):
            self.predict(image)

        self.synchronize()
