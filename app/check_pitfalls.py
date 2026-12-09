"""Pitfall checks from saved fold-9 outputs. No fold 10."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.eval.frozen_models import load_frozen, registry

f = np.load("data/processed/baseline_features.npz", allow_pickle=True)
names = [str(n) for n in f["label_names"]]
assert names == ["NORM", "MI", "STTC", "CD", "HYP"], names
m = f["split"].astype(str) == "val"
ids, Y = f["ecg_id"][m], f["Y"][m]
print("class order OK; fold 9 n =", len(ids))

for tag, path in [("attn", "results/attn/attn_val_probs.npz"),
                  ("fl", "results/fl/FROZEN_fl_val_probs.npz")]:
    d = np.load(path)
    assert np.array_equal(d["ecg_id_val"], ids), tag
    P = d["P_val"]
    print(f"\n{tag}\n{'class':<6}{'prevalence':>11}{'mean score':>11}{'pred pos':>10}{'AUC':>7}")
    for k, c in enumerate(names):
        print(f"{c:<6}{Y[:, k].mean():11.3f}{P[:, k].mean():11.3f}"
              f"{(P[:, k] > 0.5).mean():10.3f}{roc_auc_score(Y[:, k], P[:, k]):7.3f}")

model = load_frozen(registry(), "attn", "cpu")
a = model.attn_maps(torch.randn(1, 12, 1000))[0].numpy()
print("\nattn_maps", a.shape, "column sums", np.round(a.sum(0), 4),
      "| first conv in_channels", model.features[0][0].in_channels)
