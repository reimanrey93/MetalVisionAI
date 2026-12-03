"""Central model architecture factory."""

from src.models.unet import build_unet
from src.models.segformer import build_segformer


MODEL_REGISTRY = {
    "unet": build_unet,
    "segformer": build_segformer,
}


def build_model(config, pretrained=True):

    architecture = config["architecture"].lower()

    if architecture not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported architecture: {architecture}. "
            f"Available: {list(MODEL_REGISTRY)}"
        )

    return MODEL_REGISTRY[architecture](
        config,
        pretrained=pretrained
    )
