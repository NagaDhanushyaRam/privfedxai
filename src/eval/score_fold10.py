"""One-shot fold-10 scoring. Probabilities only; prints no metric.
Run from the repo root:   python -m src.eval.score_fold10
Rehearsal on fold 9:      python -m src.eval.score_fold10 --dry-run
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.waveform_data import FEATURES, load_split
from src.eval.experiments import run_path
from src.eval.fold10_artifacts import MODELS, publish
from src.eval.frozen_models import load_frozen, registry
from src.models.train import predict

DRY = "--dry-run" in sys.argv
SPLIT, N_EXPECT, OUT = (("val", 2146, "results/_dryrun_fold9") if DRY
                        else ("test", 2158, "results/fold10"))
if run_path() is not None:
    OUT = str(run_path() / Path(OUT).name)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    reg = registry(run_path())
    names = list(reg)
    if set(names) != set(MODELS):
        raise ValueError("Select an experiment with the full twelve-model study set")
    if Path(OUT).exists():
        raise FileExistsError(f"Refusing to score into existing directory {OUT}")

    models = {n: load_frozen(reg, n, dev) for n in names}   # weights SHA-256 checked here
    print(f"{len(models)} models loaded, hashes OK, device {dev}, split {SPLIT}")

    ds = load_split(SPLIT)
    f = np.load(FEATURES)
    expected = f["ecg_id"][f["split"].astype(str) == SPLIT]
    assert len(ds) == N_EXPECT, len(ds)
    assert np.array_equal(ds.ecg_id, expected), "ecg_id order"
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    loss_fn = nn.BCEWithLogitsLoss()                         # loss from predict() is unused

    probs = {}
    for n, model in models.items():
        _, P, y = predict(model, loader, loss_fn, dev)
        assert P.shape == (N_EXPECT, 5), (n, P.shape)
        assert np.isfinite(P).all() and P.min() >= 0 and P.max() <= 1, n
        assert np.array_equal(y, ds.y.numpy()), f"{n}: label order"
        probs[n] = P
    print(f"scored {len(probs)} models in memory; checks passed; no metric computed")

    publish(Path(OUT), ds.ecg_id, probs)
    print(f"Published verified predictions for {len(probs)} models in {OUT}")


if __name__ == "__main__":
    main()
