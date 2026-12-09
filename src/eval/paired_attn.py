"""Paired bootstrap differences on fold 9 (pooled): attention model minus plain CNN and each baseline."""
from pathlib import Path

import pandas as pd

from src.eval.experiments import run_path

OUTPUT_DIR = (run_path() or Path("results")) / "cnn"

BOOT = OUTPUT_DIR / "boot_val_pooled.csv"
POINT = OUTPUT_DIR / "compare_val.csv"
OUT = OUTPUT_DIR / "paired_attn.csv"
KEYS = ["metric", "label"]
LABELS = ["NORM", "MI", "STTC", "CD", "HYP", "macro"]
BASES = ["cnn", "lr", "lr_smote", "rf", "rf_smote", "svm", "svm_smote"]


def main():
    wide = pd.read_csv(BOOT).pivot_table(index=["rep"] + KEYS, columns="model", values="value")
    assert wide.shape[0] == 1000 * 18 and not wide.isna().any().any(), "incomplete replicates"
    point = (pd.read_csv(POINT).query("metric != 'ppr'")
             .pivot_table(index=KEYS, columns="model", values="value"))
    rows = []
    for base in BASES:
        d = (wide["attn"] - wide[base]).groupby(level=KEYS)
        rows.append(pd.DataFrame({"baseline": base,
                                  "diff": point["attn"] - point[base],
                                  "lo": d.quantile(0.025), "hi": d.quantile(0.975)}))
    out = pd.concat(rows).reset_index()
    out["excl0"] = (out["lo"] > 0) | (out["hi"] < 0)
    out.to_csv(OUT, index=False)

    print("PRIMARY: macro AUC, attention minus baseline, 95% paired CI")
    prim = out.query("metric == 'auc' and label == 'macro'").set_index("baseline")
    print(prim.loc[BASES, ["diff", "lo", "hi"]].round(3).to_string())
    for metric in ["auc", "f1", "mcc"]:
        t = out[out["metric"] == metric].copy()
        t["cell"] = t["diff"].map("{:+.3f}".format) + t["excl0"].map({True: "*", False: ""})
        print(f"\n{metric}: attention minus baseline ('*' = unadjusted 95% CI excludes 0)")
        print(t.pivot(index="label", columns="baseline", values="cell")
              .loc[LABELS, BASES].to_string())
    print("\nsaved", OUT)


if __name__ == "__main__":
    main()
