"""Local training for one Flower client with client-specific positive class weights."""
import numpy as np
import torch
from opacus import PrivacyEngine
from torch import nn
from torch.utils.data import DataLoader

from src.federated.accounting import multiplier
from src.models.train import pos_weight, run_epoch


def train_local(model, ds, epochs, lr, batch, dev, client="local client"):
    pw = pos_weight(ds.y, client).to(dev)                       # this client's own counts
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=lr)   # fresh optimizer state every call
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)
    model.to(dev)
    losses = []
    for _ in range(epochs):
        run_epoch(model, loader, loss_fn, opt, dev, losses)
    return float(np.mean(losses))


def train_local_dp(model, ds, epochs, lr, batch, dev, target_eps, delta, dp_rounds, clip=1.0,
                   client="local client", step_record=None):
    """Calibrate the DP-SGD component for the planned local steps."""
    pw = pos_weight(ds.y, client).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=lr)   # fresh optimizer state every call
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)
    rate = 1 / len(loader)
    sigma = multiplier(len(loader), dp_rounds * epochs, target_eps, delta)
    model.to(dev)
    private, opt, loader = PrivacyEngine().make_private(module=model, optimizer=opt, data_loader=loader,
                                                       noise_multiplier=sigma, max_grad_norm=clip)
    losses = []
    for _ in range(epochs):
        run_epoch(private, loader, loss_fn, opt, dev, losses)
    if step_record is not None:
        step_record.update(sample_rate=rate, steps=len(losses), sigma=sigma)
    return float(np.mean(losses)), sigma
