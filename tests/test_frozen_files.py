import pytest

from src.eval import frozen_models
from src.explain import iou_dp


def test_frozen_checkout_bytes(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    registry = frozen_models.registry()
    assert all(weights.is_absolute() and predictions.is_absolute()
               for _, weights, _, predictions, _ in registry.values())
    assert frozen_models.sha256(frozen_models.ROOT / iou_dp.FROZEN_CSV) == iou_dp.FROZEN_SHA


def test_altered_manifest(monkeypatch, tmp_path):
    changed = tmp_path / "manifest"
    changed.write_bytes(b"altered")
    monkeypatch.setattr(frozen_models, "MANIFEST", changed)
    with pytest.raises(ValueError, match="logged hash"):
        frozen_models.manifest_hashes()


def test_altered_attention_table(monkeypatch, tmp_path):
    changed = tmp_path / "attention.csv"
    changed.write_bytes(b"altered")
    monkeypatch.setattr(iou_dp, "FROZEN_CSV", changed)
    with pytest.raises(ValueError, match="attention CSV"):
        iou_dp.gate()
