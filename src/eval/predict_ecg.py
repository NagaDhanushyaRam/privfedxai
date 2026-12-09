"""Predict superclasses for one WFDB ECG record with the frozen models."""
import argparse

import numpy as np
import torch
import wfdb
from scipy.signal import resample_poly

from src.data.preprocessing import FS, N_SAMPLES, SCALE_MV, bandpass, check
from src.eval.frozen_models import load_frozen, registry

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]   # compared upper-case
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
TO_MV = {"mV": 1.0, "uV": 1e-3, "µV": 1e-3}


def load_ecg(path, *, allow_resampling=False):
    """WFDB record (path without extension) -> (12, 1000) float32 tensor, preprocessed like the training data."""
    rec = wfdb.rdrecord(path)
    if rec.fs != FS and not allow_resampling:
        raise ValueError("Resampled inputs failed the PTB-XL equivalence gate; experimental opt-in required")
    names = [s.strip().upper() for s in rec.sig_name]
    order = [names.index(l) for l in LEADS]                       # raises if a lead is missing
    x = rec.p_signal[:, order].astype(np.float64)
    x = x * np.array([TO_MV[rec.units[i]] for i in order])
    if not np.isfinite(x).all():
        raise ValueError("ECG contains NaN or Inf before preprocessing")
    if round(rec.fs) != FS:
        x = resample_poly(x, FS, int(round(rec.fs)), axis=0)
    x = x[:N_SAMPLES]
    check(x, "ECG input")
    scaled = (bandpass(x) / SCALE_MV).astype(np.float32)
    check(scaled, "preprocessed ECG")
    return torch.from_numpy(scaled.T.copy())


def predict(x, names=("cnn", "attn", "fl")):
    reg, out = registry(), {}
    for n in names:
        model = load_frozen(reg, n, "cpu")
        with torch.no_grad():
            out[n] = torch.sigmoid(model(x[None]))[0].numpy()
    return out

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Research predictor for PTB-XL-format WFDB records")
    parser.add_argument("record")
    parser.add_argument("--experimental-resampling", action="store_true",
                        help="Enable the conversion that failed the equivalence gate")
    args = parser.parse_args()
    for n, p in predict(load_ecg(args.record, allow_resampling=args.experimental_resampling)).items():
        print(f"{n:<5}" + "  ".join(f"{c}:{v:.3f}" for c, v in zip(CLASSES, p)), "->", [c for c, v in zip(CLASSES, p) if v > 0.5])
