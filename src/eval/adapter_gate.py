"""Gate: the adapter on PTB-XL 500 Hz files should reproduce the cached 100 Hz pipeline."""
import csv

import numpy as np

from src.data.waveform_data import load_split
from src.eval.predict_ecg import load_ecg, predict

ROOT = "data/raw/ptbxl/"


def passed(correlation, score_change):
    return correlation >= 0.99 and score_change <= 0.05


def main():
    hr = {int(r["ecg_id"]): r["filename_hr"] for r in csv.DictReader(open(ROOT + "ptbxl_database.csv"))}
    te = load_split("test")                                      # cached 100 Hz pipeline; labels are not used here
    corr, dprob = [], []
    for i in range(20):                                          # first 20 fold-10 records, fixed in advance
        ref = te.x[i]
        new = load_ecg(ROOT + hr[int(te.ecg_id[i])], allow_resampling=True)
        corr.append(np.corrcoef(ref.numpy().ravel(), new.numpy().ravel())[0, 1])
        dprob.append(np.abs(predict(ref, ("attn",))["attn"] - predict(new, ("attn",))["attn"]).max())
    print(f"signal correlation min {min(corr):.4f} (need >= 0.99) | max |dP| {max(dprob):.3f} (need <= 0.05)")
    return passed(min(corr), max(dprob))


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
