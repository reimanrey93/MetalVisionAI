"""Multi-model application-level inspection service."""

import base64
import threading

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.models.inference_engine import MetalVisionEngine
from backend.database.storage import InspectionStorage


class InspectionService:

    def __init__(self, root, device="cuda:0"):

        self.root = Path(root)
        self.device = device

        self.default_model = "unet"

        self.engines = {}

        for model_id in ["unet", "segformer"]:

            path = (
                self.root / "deployment" /
                f"metalvision_{model_id}_v1.pth"
            )

            print(f"Loading model: {model_id}")

            engine = MetalVisionEngine(
                path,
                device=device
            )

            engine.warmup(10)

            self.engines[model_id] = engine

        self.engine = self.engines[
            self.default_model
        ]

        self.storage = InspectionStorage(
            self.root / "application/inspections.db"
        )

        self.manifest = pd.read_csv(
            self.root / "processed/splits/val.csv"
        )

        self.image_dir = (
            self.root / "datasets/severstal/train_images"
        )

        self.lock = threading.Lock()

    def get_engine(self, model_id=None):

        model_id = model_id or self.default_model

        if model_id not in self.engines:

            raise ValueError(
                f"Unknown model: {model_id}"
            )

        return self.engines[model_id]

    @staticmethod
    def encode_image(image):

        success, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        )

        if not success:
            raise RuntimeError("Image encoding failed")

        return base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")

    def inspect(
        self,
        image,
        image_id,
        source,
        actual_defective=None,
        model_id=None
    ):

        engine = self.get_engine(model_id)

        if image is None:
            raise ValueError("Invalid image")

        expected = (
            engine.height,
            engine.width,
            3
        )

        if image.shape != expected:

            raise ValueError(
                f"Expected image shape {expected}, "
                f"received {image.shape}"
            )

        with self.lock:
            result = engine.predict(image)

        event = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "model_id": engine.model_id,
            "image_id": image_id,
            "source": source,
            "decision": result["decision"],
            "actual_defective": actual_defective,

            "detected_classes":
                result["detected_classes"],

            "defects": result["defects"],
            "components": result["components"],
            "timing": result["timing"]
        }

        event_id = self.storage.insert(event)

        return {
            **event,
            "id": event_id,

            "original_image":
                self.encode_image(image),

            "processed_image":
                self.encode_image(
                    result["visualization"]
                )
        }

    def inspect_sample(self, index, model_id=None):

        row = self.manifest.iloc[
            index % len(self.manifest)
        ]

        image = cv2.imread(
            str(self.image_dir / row["image_id"])
        )

        return self.inspect(
            image=image,
            image_id=row["image_id"],
            source="validation_replay",
            actual_defective=bool(not row["normal"]),
            model_id=model_id
        )

    def inspect_upload(
        self, content, filename, model_id=None
    ):

        image = cv2.imdecode(
            np.frombuffer(content, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        return self.inspect(
            image=image,
            image_id=filename,
            source="user_upload",
            model_id=model_id
        )
