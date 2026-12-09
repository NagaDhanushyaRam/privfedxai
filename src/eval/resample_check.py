"""Which 500->100 Hz method reproduces PTB-XL's own 100 Hz files? Read-only; no model."""
import csv

import numpy as np
import wfdb
from scipy.signal import decimate, resample_poly

from src.data.preprocessing import SCALE_MV, bandpass
from src.data.waveform_data import load_split

ROOT = "data/raw/ptbxl/"
hr = {int(r["ecg_id"]): r["filename_hr"] for r in csv.DictReader(open(ROOT + "ptbxl_database.csv"))}
te = load_split("test")
methods = {
    "resample_poly": lambda x: resample_poly(x, 1, 5, axis=0),
    "stride":        lambda x: x[::5],
    "decimate_fir":  lambda x: decimate(x, 5, ftype="fir", axis=0, zero_phase=True),
}
corr = {m: [] for m in methods}
for i in range(20):                                        # same 20 records as the gate
    raw = wfdb.rdrecord(ROOT + hr[int(te.ecg_id[i])]).p_signal          # (5000, 12), mV
    ref = te.x[i].numpy().T                                             # (1000, 12), cached pipeline
    for m, f in methods.items():
        new = bandpass(f(raw)) / SCALE_MV
        corr[m].append(np.corrcoef(ref.ravel(), new.ravel())[0, 1])
for m, c in corr.items():
    print(f"{m:<14} min {min(c):.4f}  mean {np.mean(c):.4f}  records below 0.99: {sum(v < 0.99 for v in c)}/20")
