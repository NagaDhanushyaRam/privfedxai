import json
from math import ceil

import pytest
import torch

from src.federated.accounting import component_epsilon, multiplier, validate_schedule
from src.models.train import pos_weight


def test_schedule_limits_and_missing_labels():
    validate_schedule(30, 30)
    validate_schedule(3, 30)
    with pytest.raises(ValueError, match="31 rounds"):
        validate_schedule(31, 30)
    with pytest.raises(ValueError, match="site3.*MI"):
        pos_weight(torch.tensor([[1, 0, 1, 1, 1]]), "site3")


@pytest.mark.parametrize("n,expected", [
    (7691, (0.64, 0.81, 2.17)), (5038, (0.69, 0.90, 2.64)),
    (3318, (0.75, 1.02, 3.20)), (332, (1.43, 2.34, 9.22)),
    (705, (1.12, 1.73, 6.56)),
])
def test_historical_schedule(n, expected, tmp_path):
    batches = ceil(n / 64)
    client = tmp_path / "example"
    client.mkdir()
    for target, logged_sigma in zip((10, 5, 1), expected):
        sigma = multiplier(batches, 30, target, 1e-5)
        assert round(sigma, 2) == logged_sigma
        record = {"sample_rate": 1 / batches, "sigma": sigma, "steps": batches}
        for index in range(1, 31):
            (client / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")
        spent = component_epsilon(tmp_path, "example", 30, 1e-5)
        assert target - 0.01 <= spent <= target
