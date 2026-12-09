"""Read the global ECGDeli annotations used by the alignment protocol."""
from pathlib import Path

import numpy as np
import wfdb

ROOT = Path(__file__).resolve().parents[2] / "data/raw/ptbxl_plus/fiducial_points/ecgdeli"


def global_base(ecg_id):
    return ROOT / f"{(ecg_id // 1000) * 1000:05d}" / f"{ecg_id:05d}_points_global"


def read(ecg_id):
    annotation = wfdb.rdann(str(global_base(ecg_id)), "atr")
    return np.asarray(annotation.sample), np.asarray(annotation.aux_note)
