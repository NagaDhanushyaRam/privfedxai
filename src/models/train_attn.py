import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.data.waveform_data import load_split
from src.eval.experiments import finish_model, start_model
from src.models.cnn_attn import ECGCNNAttn
from src.models.train import BATCH, EPOCHS, LR, SEED, pos_weight, predict, run_epoch


def main():
    torch.manual_seed(SEED)
    out = start_model("attn")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load_split("train"), load_split("val")
    pw = pos_weight(tr.y)
    print("pos_weight", pw.numpy().round(2))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw.to(dev))
    model = ECGCNNAttn().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tl = DataLoader(tr, batch_size=BATCH, shuffle=True, num_workers=0)
    vl = DataLoader(va, batch_size=256, shuffle=False, num_workers=0)

    losses, prev_med = [], None
    for ep in range(1, EPOCHS + 1):
        t, start = time.time(), len(losses)
        run_epoch(model, tl, loss_fn, opt, dev, losses)
        cur = np.array(losses[start:])
        if prev_med is not None and cur.max() > 10 * prev_med:
            print(f"  SPIKE: max batch loss {cur.max():.2f} > 10 x {prev_med:.3f}")
        prev_med = float(np.median(cur))
        vloss, p, y = predict(model, vl, loss_fn, dev)
        print(f"ep {ep:2d} train {cur.mean():.4f} val {vloss:.4f} "
              f"val macro AUC {roc_auc_score(y, p, average='macro'):.4f} ({time.time() - t:.0f}s)", flush=True)

    torch.save(model.state_dict(), out / "weights.pt")
    np.save(out / "batch_loss.npy", np.array(losses))
    np.savez(out / "validation.npz", ecg_id_val=va.ecg_id, P_val=p)
    finish_model(out, roc_auc_score(y, p, average="macro"))


if __name__ == "__main__":
    main()
