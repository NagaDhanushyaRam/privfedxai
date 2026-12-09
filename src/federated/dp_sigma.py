"""Noise multiplier per client and target epsilon (record-level DP-SGD; 30 rounds x 1 epoch; batch 64).
Historical probe used batch/n; the production sweep used 1/len(loader)."""
from math import ceil

from src.federated.accounting import multiplier

N_TRAIN = {"site0": 7691, "site1": 5038, "site2": 3318, "site3": 332, "rest": 705}
BATCH, ROUNDS, DELTA = 64, 30, 1e-5

print("client   q      " + "  ".join(f"eps={e:<5}" for e in (10, 5, 1)))
for c, n in N_TRAIN.items():
    batches = ceil(n / BATCH)
    q = 1 / batches
    sig = [multiplier(batches, ROUNDS, e, DELTA)
           for e in (10, 5, 1)]
    print(f"{c:6s} {q:.4f}  " + "  ".join(f"{s:9.2f}" for s in sig))
