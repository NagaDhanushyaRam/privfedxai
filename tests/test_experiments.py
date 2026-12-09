import numpy as np
import pytest
import torch

from src.eval import experiments
from src.eval.frozen_models import load_frozen, registry
from src.models.cnn import ECGCNN


def test_completed_run_replay_and_overwrite_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RUNS", tmp_path)
    monkeypatch.setenv("PRIVFEDXAI_RUN", "test")
    directory = experiments.start_model("cnn")
    with pytest.raises(FileExistsError):
        experiments.start_model("cnn")
    with pytest.raises(ValueError, match="No completed"):
        registry(directory.parent)
    model = ECGCNN()
    torch.save(model.state_dict(), directory / "weights.pt")
    np.savez(directory / "validation.npz", ecg_id_val=[1], P_val=[[0.5] * 5])
    experiments.finish_model(directory, 0.75)
    restored = load_frozen(registry(directory.parent), "cnn", "cpu")
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    (directory / "weights.pt").write_bytes(b"modified")
    with pytest.raises(SystemExit, match="HASH MISMATCH"):
        load_frozen(registry(directory.parent), "cnn", "cpu")
