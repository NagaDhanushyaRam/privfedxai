"""Pooled fold-9 bootstrap replicates for every model (paired by construction)."""
from pathlib import Path

import pandas as pd

from src.eval.bootstrap import bootstrap
from src.eval.experiments import run_path
from src.eval.loading import MODELS

OUTPUT_DIR = (run_path() or Path("results")) / "cnn"

OUT = OUTPUT_DIR / "boot_val_pooled.csv"


def main():
    parts = []
    for model in MODELS:
        b = bootstrap(model, "val", n_boot=1000, seed=0)
        parts.append(b[b["client"] == "pooled"].assign(model=model))
        print(model, "done", flush=True)
    pd.concat(parts, ignore_index=True).to_csv(OUT, index=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
