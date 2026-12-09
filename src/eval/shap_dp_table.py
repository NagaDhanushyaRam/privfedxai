"""SHAP lead importance for fl and run 1 of eps 10/5/1, and the Spearman correlation of each
lead profile with fl's. Re-runnable; reads the four saved SHAP files only.
python -m src.eval.shap_dp_table            self-test only (no data)
python -m src.eval.shap_dp_table --build    self-test, then CSVs + PNG"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.ptbxl_meta import SUPERCLASSES
from src.eval.shap_table import LEADS, lead_importance

MODELS = ["fl", "dp_eps10_r1", "dp_eps5_r1", "dp_eps1_r1"]
RECORDS = "results/shap/shap_records_fold9.csv"
DIR = Path("results/shap_dp")


def rho_table(tabs):
    """tabs: model -> lead_importance table. Spearman across the 12 leads of each model vs fl, per class."""
    rows = []
    for cls in SUPERCLASSES:
        ref = tabs["fl"].query("`class` == @cls").set_index("lead").loc[LEADS, "mean_abs_shap"]
        for m in MODELS[1:]:
            v = tabs[m].query("`class` == @cls").set_index("lead").loc[LEADS, "mean_abs_shap"]
            rows.append({"class": cls, "model": m, "rho_vs_fl": spearmanr(ref, v)[0],
                         "top_lead": v.idxmax(), "top_lead_fl": ref.idxmax(), "ratio_max_min": v.max() / v.min()})
    return pd.DataFrame(rows)


def selftest():
    base = np.arange(1.0, 13.0)
    mk = lambda v: pd.DataFrame([(c, l, x) for c in SUPERCLASSES for l, x in zip(LEADS, v)],
                                columns=["class", "lead", "mean_abs_shap"])
    t = rho_table({"fl": mk(base), "dp_eps10_r1": mk(base * 3), "dp_eps5_r1": mk(base[::-1]), "dp_eps1_r1": mk(base)})
    assert np.allclose(t.query("model == 'dp_eps10_r1'").rho_vs_fl, 1.0)
    assert np.allclose(t.query("model == 'dp_eps5_r1'").rho_vs_fl, -1.0)
    assert (t.query("model == 'dp_eps10_r1'").top_lead == "V6").all()
    print("selftest OK (synthetic profiles)")


def build():
    selftest()
    rec = pd.read_csv(RECORDS)
    tabs = {}
    for m in MODELS:
        z = np.load(DIR / f"{m}_shap_fold9.npz")
        assert str(z["model"]) == m and int(z["nsamples"]) == 1000 and int(z["rseed"]) == 0, f"{m}: unexpected SHAP sampling settings"
        assert z["phi"].shape[1:] == (12, 1000, 5), z["phi"].shape
        assert set(rec["ecg_id"].tolist()) == set(z["ecg_id"].tolist()), f"{m}: records differ from the CSV"
        tabs[m] = lead_importance(z["phi"], z["ecg_id"], rec)
    long = pd.concat([t.assign(model=m) for m, t in tabs.items()], ignore_index=True)
    long.to_csv(DIR / "lead_importance_dp_fold9.csv", index=False)
    r = rho_table(tabs)
    r.to_csv(DIR / "lead_rho_vs_fl_fold9.csv", index=False)
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6), sharey=True)
    for ax, cls in zip(axes, SUPERCLASSES):
        for k, m in enumerate(MODELS):
            d = tabs[m].query("`class` == @cls")
            ax.bar(np.arange(12) + (k - 1.5) * 0.2, d["mean_abs_shap"], width=0.2, label=m)
        ax.set_xticks(range(12))
        ax.set_xticklabels(LEADS, rotation=90, fontsize=7)
        ax.set_title(cls)
    axes[0].set_ylabel("mean |SHAP| (logit units)")
    axes[0].legend(fontsize=7)
    fig.suptitle("FL and DP (run 1 per eps), fold 9: SHAP importance per lead, same 99 records as the central model")
    fig.tight_layout()
    fig.savefig(DIR / "lead_importance_dp_fold9.png", dpi=150)
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    print(r.pivot(index="class", columns="model", values="rho_vs_fl")[MODELS[1:]])
    print(r.pivot(index="class", columns="model", values="top_lead")[MODELS[1:]].assign(fl=r.groupby("class").top_lead_fl.first()))
    print("saved to", DIR)


if __name__ == "__main__":
    build() if "--build" in sys.argv else selftest()
