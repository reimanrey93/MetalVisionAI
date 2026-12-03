import torch

from src.anomaly_detection.patchcore import PatchCore


def test_feature_extraction():

    model = PatchCore(
        embedding_dim=128,
        pretrained=False
    )

    x = torch.randn(1, 3, 64, 128)

    features, shape = model.extract_features(x)

    assert features.shape == (1, 128, 128)
    assert shape == (8, 16)
    assert torch.isfinite(features).all()


def test_coreset_selection():

    model = PatchCore(
        embedding_dim=128,
        pretrained=False
    )

    candidates = torch.randn(64, 128)

    model.fit_coreset(
        candidates, bank_size=16
    )

    assert model.memory_bank.shape == (16, 128)
    assert torch.isfinite(model.memory_bank).all()


def test_anomaly_map():

    model = PatchCore(
        embedding_dim=128,
        pretrained=False
    )

    x = torch.randn(1, 3, 64, 128)

    features, _ = model.extract_features(x)

    model.memory_bank = features[0, :32].clone()

    scores, maps = model.predict(x)

    assert scores.shape == (1,)
    assert maps.shape == (1, 64, 128)
    assert torch.isfinite(scores).all()
    assert torch.isfinite(maps).all()
    assert (maps >= 0).all()
