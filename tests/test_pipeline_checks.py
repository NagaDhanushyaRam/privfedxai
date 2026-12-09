from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import ArrayRecord

from app import backend
from fl_app.fedecg import client_app
from src.data.partitions import assign
from src.data.ptbxl_meta import load_metadata
from src.data.waveform_data import WaveformSet
from src.eval import bootstrap, experiments, predict_ecg, table_fold10
from src.eval.adapter_gate import passed
from src.eval.metrics import per_class_auc
from src.models.cnn_attn import ECGCNNAttn


def test_metadata_and_site_partition(tmp_path):
    rows = pd.DataFrame({"ecg_id": [1, 2, 3, 4], "site": [0, 4, None, 2],
                         "strat_fold": [1, 9, 10, 1],
                         "scp_codes": ["{'A': 100}", "{'B': 80}", "{'A': 0, 'B': 80}", "{'X': 20}"]})
    rows.to_csv(tmp_path / "ptbxl_database.csv", index=False)
    codes = pd.DataFrame({"diagnostic": [1, 1, 0], "diagnostic_class": ["MI", "CD", ""]},
                         index=["A", "B", "X"])
    codes.to_csv(tmp_path / "scp_statements.csv")
    df = assign(load_metadata(tmp_path))
    assert list(df.index) == [1, 2, 3]
    assert list(df.client) == ["site0", "rest", "rest"]
    assert list(df.split) == ["train", "val", "test"]
    assert list(df.loc[3, ["MI", "CD", "NORM"]]) == [1, 1, 0]


def test_auc_and_paired_resampling(monkeypatch):
    y = np.tile([[1, 0, 1, 0, 1], [0, 1, 0, 1, 1]], (5, 1))
    auc = per_class_auc(y, y)
    assert np.all(auc[:4] == 1) and np.isnan(auc[-1])
    y = np.tile([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], (50, 1))
    scores = np.array(y, dtype=float)
    sites = np.repeat(bootstrap.CLIENTS, 20)
    monkeypatch.setattr(bootstrap, "load_split", lambda *_: (y, scores, sites))
    expected = bootstrap.bootstrap("lr", "val", n_boot=2)
    actual = table_fold10.boot_runs(y, [scores] * 3, sites, n_boot=2)
    pd.testing.assert_frame_equal(expected, actual)


@pytest.mark.parametrize("epsilon", [0, 5])
def test_client_message_and_step_receipt(tmp_path, monkeypatch, epsilon):
    monkeypatch.setattr(experiments, "RUNS", tmp_path)
    model = ECGCNNAttn()
    labels = torch.tensor([[0., 1., 0., 1., 0.], [1., 0., 1., 0., 1.]])
    ds = WaveformSet(torch.zeros(2, 12, 64), labels, np.arange(2))
    monkeypatch.setattr(client_app, "load_client", lambda *_: ds)
    monkeypatch.setattr(client_app, "Message", lambda content, reply_to: content)
    rc = {"dp-epsilon": epsilon, "dp-rep": 1, "dp-rounds": 30, "num-server-rounds": 1,
          "experiment": "unit", "dp-delta": 1e-5, "dp-clip": 1., "local-epochs": 1, "batch-size": 2}
    context = SimpleNamespace(node_config={"num-partitions": 5, "partition-id": 0}, run_config=rc)
    msg = SimpleNamespace(content={"arrays": ArrayRecord(model.state_dict()), "config": {"lr": 0.001, "server-round": 1}})
    reply = client_app.train(msg, context)
    assert set(reply) == {"arrays", "metrics"}
    assert set(reply["metrics"]) == {"train_loss", "num-examples"}
    assert set(reply["arrays"].to_torch_state_dict()) == set(model.state_dict())
    if epsilon:
        import json
        path = tmp_path / "unit/dp_eps5_r1/site0/1.json"
        record = json.loads(path.read_text())
        assert record["steps"] == 1 and record["sample_rate"] == 1 and record["sigma"] > 0
        with pytest.raises(FileExistsError):
            client_app.train(msg, context)


def test_table_cache_and_adapter_limits(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    path.write_text("model,client,label,metric,value,lo,hi,vmin,vmax\nfl,pooled,macro,auc,.7,.6,.8,,\n")
    monkeypatch.setattr(backend, "TABLE", path)
    backend._load_table.cache_clear()
    for _ in range(5):
        assert backend.fold10_metrics("fl").loc["auc", "value"] == 0.7
    assert backend._load_table.cache_info().misses == 1
    path.write_text(path.read_text().replace(".7,", ".751,"))
    assert backend.fold10_metrics("fl").loc["auc", "value"] == .751
    assert passed(.99, .05)
    assert not passed(.9425, .285)


def test_ecg_input_requires_opt_in_and_finite_values(monkeypatch):
    record = SimpleNamespace(
        fs=500,
        sig_name=predict_ecg.LEADS,
        units=["mV"] * 12,
        p_signal=np.zeros((5000, 12)),
    )
    monkeypatch.setattr(predict_ecg.wfdb, "rdrecord", lambda path: record)

    with pytest.raises(ValueError, match="opt-in"):
        predict_ecg.load_ecg("synthetic")

    converted = predict_ecg.load_ecg("synthetic", allow_resampling=True)
    assert converted.shape == (12, 1000)

    record.fs = 100
    record.p_signal = np.zeros((1000, 12))
    assert predict_ecg.load_ecg("synthetic").shape == (12, 1000)

    for invalid_value in (np.nan, np.inf):
        record.p_signal[0, 0] = invalid_value
        with pytest.raises(ValueError, match="NaN or Inf"):
            predict_ecg.load_ecg("synthetic")
