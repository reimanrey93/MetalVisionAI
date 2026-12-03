import pytest
import torch

from src.models.factory import build_model


@pytest.mark.parametrize(
    "architecture,encoder",
    [
        ("unet", "resnet34"),
        ("segformer", "mit_b2")
    ]
)
def test_model_output_shape(architecture, encoder):

    model = build_model(
        {
            "architecture": architecture,
            "encoder": encoder,
            "encoder_weights": None
        },
        pretrained=False
    ).eval()

    x = torch.randn(1, 3, 64, 128)

    with torch.inference_mode():
        output = model(x)

    assert output.shape == (1, 4, 64, 128)
    assert torch.isfinite(output).all()


def test_invalid_architecture():

    with pytest.raises(ValueError):

        build_model({
            "architecture": "invalid_model"
        })
