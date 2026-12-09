import numpy as np
import pytest

from app import backend as B
from src.eval.experiments import checksum


@pytest.mark.replay
def test_scores_match_saved_fold9_probs():
    d = B.load_demo()
    for name, (_, _, _, path, digest) in B.model_registry().items():
        if digest is not None:
            assert checksum(path) == digest, path
        ref = np.load(path)
        row = {int(e): i for i, e in enumerate(ref["ecg_id_val"])}
        for k in range(5):
            got = B.score(d["x"][k], name)
            want = ref["P_val"][row[int(d["ecg_id"][k])]]
            assert np.abs(got - want).max() < 1e-3, (name, int(d["ecg_id"][k]))


@pytest.mark.replay
def test_attention_shape_and_sums():
    a = B.attention(B.load_demo()["x"][0])
    assert a.shape == (125, 5) and np.allclose(a.sum(0), 1, atol=1e-4)


def test_table_matches_log():
    for model, auc in {"fl": 0.9195, "dp_eps10": 0.8578, "dp_eps5": 0.8477, "dp_eps1": 0.8119}.items():
        m = B.fold10_metrics(model)
        assert set(m.index) == {"auc", "f1", "mcc", "ppr"}, (model, list(m.index))
        assert abs(m.loc["auc", "value"] - auc) < 5e-4, model
