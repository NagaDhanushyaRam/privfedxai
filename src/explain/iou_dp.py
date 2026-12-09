"""IoU and peak-hit of the FL and DP attention models on fold 9. Uses the central attention scoring protocol.
python -m src.explain.iou_dp --gate   reproduce the central attention scores from the frozen CSV (no new result)
python -m src.explain.iou_dp          score fl + the nine DP runs; written once to results/iou_dp/"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.waveform_data import load_split
from src.eval.frozen_models import load_frozen, registry, sha256
from src.explain.iou_run import SCORED, check_labels, collect

OUT = Path("results/iou_dp")
FROZEN_CSV = "results/attn/iou_fold9_long_FROZEN.csv"
FROZEN_SHA = "21c2ac97697ae5c25301b2342f990a1da0605c6647a68771b1cb690e9eb1b09d"
EPS = (10, 5, 1)
MODELS = ["fl"] + [f"dp_eps{e}_r{r}" for e in EPS for r in (1, 2, 3)]
METRICS = ("peak_beat_iou", "peak_beat_hit0", "peak_beat_hit1")


def maps(model, ds):
    with torch.no_grad():
        a = np.concatenate([model.attn_maps(ds.x[s:s + 256]).numpy() for s in range(0, len(ds.x), 256)])
    assert a.shape[1:] == (125, 5) and np.allclose(a.sum(1), 1, atol=1e-4)
    return a


def gate():
    """The new code path must reproduce the reference scores for the frozen attention model."""
    if sha256(FROZEN_CSV) != FROZEN_SHA:
        raise ValueError("Frozen attention CSV changed")
    ds = load_split("val")
    check_labels(ds)
    new = collect(ds, maps(load_frozen(registry(), "attn", "cpu"), ds))
    old = pd.read_csv(FROZEN_CSV)
    key = ["cls", "ecg_id"]
    new, old = new.sort_values(key).reset_index(drop=True), old.sort_values(key).reset_index(drop=True)
    assert list(new.columns) == list(old.columns), (list(new.columns), list(old.columns))
    assert (new[key].to_numpy() == old[key].to_numpy()).all(), "record lists differ"
    num = [c for c in old.columns if c not in key]
    np.testing.assert_allclose(new[num].to_numpy(float), old[num].to_numpy(float), atol=1e-6, equal_nan=True)
    print(f"GATE OK: {len(new)} rows match the frozen table (max abs diff "
          f"{np.nanmax(np.abs(new[num].to_numpy(float) - old[num].to_numpy(float))):.2e})")


def summarize(long, B=2000, seed=0):
    """Arms: fl (one run) and eps10/5/1 (per record, mean of the 3 runs). Record-level bootstrap,
    one set of resamples per class, shared by all arms, so differences to fl are paired."""
    rows = []
    for c in SCORED:
        d = long[(long.cls == c) & (long.n_beats > 0)]
        n = d.ecg_id.nunique()
        idx = np.random.default_rng(seed).integers(0, n, (B, n))
        for m in METRICS:
            w = d.pivot(index="ecg_id", columns="model", values=m).astype(float)
            arms = {"fl": w[["fl"]], **{f"eps{e}": w[[f"dp_eps{e}_r{r}" for r in (1, 2, 3)]] for e in EPS}}
            fl_bs = w["fl"].to_numpy()[idx].mean(1)
            for arm, cols in arms.items():
                v = cols.mean(axis=1).to_numpy()
                bs = v[idx].mean(1)
                runs = cols.mean(axis=0)
                row = {"cls": c, "arm": arm, "metric": m, "n": n, "mean": v.mean(),
                       "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5),
                       "run_min": runs.min(), "run_max": runs.max()}
                if arm != "fl":
                    dif = bs - fl_bs
                    row.update(diff_vs_fl=v.mean() - w["fl"].mean(),
                               diff_lo=np.percentile(dif, 2.5), diff_hi=np.percentile(dif, 97.5))
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    if (OUT / "iou_dp_long.csv").exists():
        sys.exit("scored once. A rerun after seeing numbers counts as tuning; rerun only after a crash.")
    ds = load_split("val")
    check_labels(ds)
    reg, parts = registry(), []
    for name in MODELS:
        df = collect(ds, maps(load_frozen(reg, name, "cpu"), ds))
        df.insert(0, "model", name)
        parts.append(df)
        print(name, len(df), flush=True)
    long = pd.concat(parts, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    long.to_csv(OUT / "iou_dp_long.csv", index=False)
    s = summarize(long)
    s.to_csv(OUT / "iou_dp_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format)
    for m in METRICS:
        print(m)
        print(s[s.metric == m].pivot(index="cls", columns="arm", values="mean")[["fl", "eps10", "eps5", "eps1"]])


if __name__ == "__main__":
    gate() if "--gate" in sys.argv else main()
