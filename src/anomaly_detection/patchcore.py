"""Memory-efficient PatchCore variant for steel inspection."""

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import (
    wide_resnet50_2,
    Wide_ResNet50_2_Weights
)

from tqdm import tqdm


class PatchCore(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        pretrained=True,
        seed=42,
        feature_layers="l23",
        normalize_embeddings=False
    ):

        super().__init__()

        weights = (
            Wide_ResNet50_2_Weights.DEFAULT
            if pretrained else None
        )

        backbone = wide_resnet50_2(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        for parameter in self.parameters():
            parameter.requires_grad_(False)

        generator = torch.Generator()
        generator.manual_seed(seed)

        if feature_layers not in ("l12", "l23"):
            raise ValueError(feature_layers)

        self.feature_layers = feature_layers
        self.normalize_embeddings = normalize_embeddings

        input_dim = 768 if feature_layers == "l12" else 1536

        projection = torch.randn(
            input_dim,
            embedding_dim,
            generator=generator
        ) / math.sqrt(embedding_dim)

        self.register_buffer(
            "projection",
            projection
        )

        self.register_buffer(
            "memory_bank",
            torch.empty(0, embedding_dim),
            persistent=False
        )

        self.embedding_dim = embedding_dim

        self.eval()

    @torch.inference_mode()
    def extract_features(self, images):

        x = self.stem(images)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)

        if self.feature_layers == "l12":
            low, high = f1, f2
        else:
            f3 = self.layer3(f2)
            low, high = f2, f3

        low = F.avg_pool2d(
            low,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False
        )

        high = F.avg_pool2d(
            high,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False
        )

        high = F.interpolate(
            high,
            size=low.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        features = torch.cat([low, high], dim=1)

        b, c, h, w = features.shape

        features = (
            features.permute(0, 2, 3, 1)
            .reshape(b, h * w, c)
            .float()
        )

        embeddings = features @ self.projection

        if self.normalize_embeddings:
            embeddings = F.normalize(
                embeddings, p=2, dim=-1
            )

        return embeddings.float(), (h, w)

    @torch.inference_mode()
    def fit_coreset(
        self,
        candidates,
        bank_size=4096,
        seed=42
    ):

        if len(candidates) == 0:
            raise ValueError("Empty candidate bank")

        bank_size = min(bank_size, len(candidates))

        device = self.projection.device

        candidates = candidates.to(
            device=device,
            dtype=torch.float32
        ).contiguous()

        generator = torch.Generator(device=device)
        generator.manual_seed(seed)

        selected = torch.empty(
            bank_size,
            dtype=torch.long,
            device=device
        )

        selected[0] = torch.randint(
            len(candidates),
            (1,),
            generator=generator,
            device=device
        )[0]

        min_distances = torch.full(
            (len(candidates),),
            float("inf"),
            device=device
        )

        norms = candidates.square().sum(dim=1)

        for i in tqdm(
            range(bank_size),
            desc="Greedy coreset"
        ):

            center = candidates.index_select(
                0, selected[i:i+1]
            ).squeeze(0)

            distances = (
                norms
                + center.square().sum()
                - 2.0 * (candidates @ center)
            ).clamp_min(0)

            min_distances = torch.minimum(
                min_distances,
                distances
            )

            min_distances.scatter_(
                0, selected[i:i+1], -1.0
            )

            if i + 1 < bank_size:

                selected[i + 1] = (
                    min_distances.argmax()
                )

        self.memory_bank = (
            candidates.index_select(0, selected)
            .contiguous()
        )

    @torch.inference_mode()
    def predict(
        self,
        images,
        query_chunk=2048
    ):

        if self.memory_bank.numel() == 0:
            raise RuntimeError("Memory bank is not initialized")

        embeddings, (h, w) = self.extract_features(
            images
        )

        b, n, d = embeddings.shape

        queries = embeddings.reshape(-1, d)

        distances = []

        for chunk in queries.split(query_chunk):

            distance = torch.cdist(
                chunk,
                self.memory_bank,
                p=2
            )

            distances.append(
                distance.min(dim=1).values
            )

        patch_scores = torch.cat(
            distances
        ).reshape(b, h, w)

        image_scores = patch_scores.flatten(1).amax(1)

        anomaly_maps = F.interpolate(
            patch_scores.unsqueeze(1),
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False
        ).squeeze(1)

        return image_scores, anomaly_maps


def visualize_anomaly(image, anomaly_map, threshold):

    anomaly_map = np.asarray(
        anomaly_map,
        dtype=np.float32
    )

    # Use a common visualization scale based on calibration.
    normalized = np.clip(
        anomaly_map / max(2.0 * threshold, 1e-8),
        0,
        1
    )

    heatmap = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image, 0.55,
        heatmap, 0.45,
        0
    )

    return heatmap, overlay
