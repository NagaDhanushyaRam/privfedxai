import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.data.ptbxl_meta import SUPERCLASSES
from src.data.waveform_data import load_split
from src.eval.experiments import finish_model, start_model
from src.models.cnn import ECGCNN

EPOCHS, BATCH, LR, SEED = 30, 64, 1e-3, 0


def pos_weight(y, population="central training"):
    pos = y.sum(0)
    missing = [name for name, count in zip(SUPERCLASSES, pos) if count == 0]
    if missing:
        raise ValueError(f"{population} has no positive records for {', '.join(missing)}")
    return (len(y) - pos) / pos


def run_epoch(model, loader, loss_fn, opt, dev, losses):
    model.train()
    for x, y in loader:
        loss = loss_fn(model(x.to(dev)), y.to(dev))
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {len(losses)}")
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())


@torch.no_grad()
def predict(model, loader, loss_fn, dev):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(dev)).cpu()); ys.append(y)
    logits, ys = torch.cat(logits), torch.cat(ys)
    vloss = loss_fn(logits.to(dev), ys.to(dev)).item()
    return vloss, torch.sigmoid(logits).numpy(), ys.numpy()


def main():
    torch.manual_seed(SEED)
    out = start_model("cnn")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = load_split("train"), load_split("val")
    pw = pos_weight(tr.y)
    print("pos_weight", pw.numpy().round(2))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw.to(dev))
    model = ECGCNN().to(dev)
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
