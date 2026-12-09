"""Load a saved baseline output aligned with labels and client for one split."""

import numpy as np

from src.data.waveform_data import FEATURES, ROOT
from src.eval.experiments import checksum, run_path

RESULTS = ROOT / "results/baselines"

MODELS = {
    "lr": ("lr_probs.npz", "P", 0.5),
    "lr_smote": ("lr_smote_probs.npz", "P", 0.5),
    "svm": ("svm_scores.npz", "S", 0.0),
    "svm_smote": ("svm_smote_scores.npz", "S", 0.0),
    "rf": ("rf_probs.npz", "P", 0.5),
    "rf_smote": ("rf_smote_probs.npz", "P", 0.5),
    "cnn": ("../cnn/cnn_val_probs.npz", "P", 0.5),
    "attn": ("../attn/attn_val_probs.npz", "P", 0.5),
}


def load_split(model, split):
    if split not in ("val", "test") or (model in ("cnn", "attn") and split == "test"):
        raise ValueError(f"Unsupported baseline-loader selection {model}/{split}; use the fold-10 loader for neural test predictions")
    fname, prefix, _ = MODELS[model]
    f = np.load(FEATURES, allow_pickle=True)
    path = RESULTS / fname
    if run_path() is not None and model in ("cnn", "attn"):
        from src.eval.frozen_models import registry
        _, _, _, path, digest = registry(run_path())[model]
        if checksum(path) != digest:
            raise ValueError(f"Validation predictions changed for {model}")
    r = np.load(path)
    m = f["split"].astype(str) == split
    assert (r[f"ecg_id_{split}"] == f["ecg_id"][m]).all(), "row misalignment"
    return f["Y"][m], r[f"{prefix}_{split}"], f["client"][m].astype(str)
