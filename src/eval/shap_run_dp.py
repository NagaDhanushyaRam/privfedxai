"""SHAP (GradientExplainer, fixed sampling settings) for fl and run 1 of each epsilon, fold 9, shared record selection.
python -m src.eval.shap_run_dp --dry-run   2 records, nsamples 50, files get a _dry_ prefix
python -m src.eval.shap_run_dp             one file per model; a finished file is never overwritten"""
import os
import sys
import time

import numpy as np
import pandas as pd
import shap
import torch

from src.data.waveform_data import load_split
from src.eval.frozen_models import load_frozen, registry, sha256

DRY = "--dry-run" in sys.argv
MODELS = ["fl", "dp_eps10_r1", "dp_eps5_r1", "dp_eps1_r1"]
RECORDS = "results/shap/shap_records_fold9.csv"
OUTDIR = "results/shap_dp"
NSAMPLES, BATCH = (50, 2) if DRY else (1000, 10)


def explain(model, bg, x):
    ex = shap.GradientExplainer(model, bg)
    parts = []
    for b in range(0, len(x), BATCH):
        phi = np.asarray(ex.shap_values(x[b:b + BATCH], nsamples=NSAMPLES, rseed=0))
        assert phi.shape == (len(x[b:b + BATCH]), 12, 1000, 5), phi.shape
        assert np.isfinite(phi).all(), f"non-finite values in batch starting at {b}"
        parts.append(phi.astype(np.float32))
    return np.concatenate(parts)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    ids = sorted(pd.read_csv(RECORDS)["ecg_id"].unique())          # ascending ecg_id
    if DRY:
        ids = ids[:2]
    tr = load_split("train")
    bg = tr.x[np.random.default_rng(0).permutation(len(tr))[:50]]   # fixed training background
    del tr
    va = load_split("val")                                          # fold 9 only
    row = {int(e): i for i, e in enumerate(va.ecg_id)}
    idx = [row[int(e)] for e in ids]
    x, y = va.x[idx], va.y[idx].numpy()
    del va
    reg = registry()
    for name in MODELS:
        out = f"{OUTDIR}/{'_dry_' if DRY else ''}{name}_shap_fold9.npz"
        if os.path.exists(out):
            print("exists, skipped:", out)
            continue
        torch.manual_seed(0)
        model = load_frozen(reg, name, "cpu")
        t0 = time.time()
        phi = explain(model, bg, x)
        with torch.no_grad():                                       # additivity diagnostic, logits
            gap = (model(x) - model(bg).mean(0)).numpy()
        err = np.abs(phi.sum(axis=(1, 2)) - gap)
        tmp = out + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, ecg_id=np.array(ids), phi=phi, gap=gap, y=y, nsamples=NSAMPLES,
                     rseed=0, batch=BATCH, model=name)
        os.replace(tmp, out)
        print(f"{name}: {len(ids)} records, {time.time() - t0:.0f} s, additivity median {np.median(err):.3f} "
              f"max {err.max():.3f}\n  {sha256(out)}  {out}", flush=True)


if __name__ == "__main__":
    main()
