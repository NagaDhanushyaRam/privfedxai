import subprocess

import numpy as np
import pytest

from src.eval import experiments
from src.eval import fold10_artifacts as artifacts
from src.eval.loading import load_split
from src.federated import dp_fairness, run_sweep


def test_publication_recovery_and_integrity(tmp_path, monkeypatch):
    dest = tmp_path / "fold10"
    scores = {n: np.zeros((1, 5)) for n in artifacts.MODELS}
    with monkeypatch.context() as m:
        def interrupt(*args, **kwargs):
            raise OSError("interrupted")
        m.setattr(artifacts.np, "savez", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            artifacts.publish(dest, [1], scores)
    assert not dest.exists()
    artifacts.publish(dest, [1], scores)
    artifacts.verify(dest)
    with pytest.raises(FileExistsError):
        artifacts.publish(dest, [1], scores)
    (dest / "cnn_test_probs.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="altered"):
        artifacts.verify(dest)


def test_sweep_stops_on_failed_command(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "RUNS", tmp_path)
    monkeypatch.setenv("PRIVFEDXAI_RUN", "trial")
    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd)
    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        run_sweep.main()
    assert [p.name for p in (tmp_path / "trial").iterdir()] == ["dp_eps10_r1.log"]
    with pytest.raises(FileExistsError):
        run_sweep.main()


def test_missing_rep_cannot_be_renumbered(tmp_path, monkeypatch):
    features = tmp_path / "features.npz"
    np.savez(features, Y=np.array([[0]*5, [1]*5]), split=["val", "val"])
    probs = tmp_path / "validation.npz"
    np.savez(probs, P_val=np.array([[0.1]*5, [0.9]*5]))
    item = (None, None, None, probs, experiments.checksum(probs))
    monkeypatch.setattr(dp_fairness, "FEATURES", features)
    monkeypatch.setattr(dp_fairness, "registry", lambda exp: dict(fl=item, dp_eps10_r1=item, dp_eps10_r3=item))
    monkeypatch.setattr(dp_fairness, "load_fl_val", lambda p: np.load(p)["P_val"])
    monkeypatch.setattr(dp_fairness, "run_path", lambda: tmp_path)
    with pytest.raises(ValueError, match="dp_eps10_r2"):
        dp_fairness.main()
    assert not (tmp_path / "dp_fairness_long_v2.csv").exists()


def test_invalid_loader_pair():
    with pytest.raises(ValueError, match="cnn/test"):
        load_split("cnn", "test")
