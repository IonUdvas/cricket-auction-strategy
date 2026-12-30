"""Training the value network on batches of whole players, and reading its predictions."""

import numpy as np
import torch
from torch.utils.data import DataLoader, SequentialSampler, BatchSampler

INPUTS = ("player_features", "role_features", "team", "team_state", "auction_state")

# Columns of the table that go with the predictions.
KEEP = ["playerId", "playerName", "team", "role", "basePrice", "auctionPrice", "observation_type", "could_bid",
        "auction_year", "auction_order", "players_completed", "players_remaining",
        "remaining_purse", "remaining_slots", "players_bought", "isPlayerOverseas"]


def _loss(model, batch, criterion):
    output = model(*(batch[k] for k in INPUTS), lot_index=batch["lot_id"])
    return criterion(mu=output["mu_effective"], sigma=output["sigma"], tau=output["tau"], lower_bid=batch["lower_bid"],
                     upper_bid=batch["upper_bid"], lot_index=batch["lot_id"], war=batch["war"])


def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm=5.0):
    """One pass over the data. Returns the mean loss."""
    model.train()
    total = 0.0
    for batch in loader:
        loss = _loss(model, {k: v.to(device) for k, v in batch.items()}, criterion)
        optimizer.zero_grad()
        loss.backward()
        # A far-off player keeps his gradient; only the size of the whole step is bounded.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        for name, p in model.named_parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError(f"{name} became NaN after a training step")
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def mean_loss(model, loader, criterion, device):
    model.eval()
    return sum(_loss(model, {k: v.to(device) for k, v in batch.items()}, criterion).item() for batch in loader) / len(loader)


def train(model, train_loader, valid_loader, criterion, optimizer, device, epochs, max_grad_norm=5.0):
    """
    `epochs` passes over the data. The loss on the held-out auction is only printed: it neither
    stops the training nor picks the weights. Returns {"train": [...], "valid": [...]}.
    """
    history = {"train": [], "valid": []}
    for epoch in range(epochs):
        history["train"].append(train_one_epoch(model, train_loader, criterion, optimizer, device, max_grad_norm))
        history["valid"].append(mean_loss(model, valid_loader, criterion, device))
        print(f"Epoch {epoch + 1:3d}/{epochs} | training loss {history['train'][-1]:.4f} | held-out auction {history['valid'][-1]:.4f}")
    return history


@torch.no_grad()
def predict(model, dataset, device, batch_size=256):
    """
    {"mu", "sigma", "mu_effective", "log_phi", "tau"}: (N,) arrays in the order of the rows. tau is
    averaged over all rows of a player, as in the training.
    """
    model.eval()
    loader = DataLoader(dataset, sampler=BatchSampler(SequentialSampler(dataset), batch_size, drop_last=False), batch_size=None)
    parts = [model(*(batch[k].to(device) for k in INPUTS)) for batch in loader]
    out = {k: torch.cat([p[k].squeeze(-1).cpu() for p in parts]).numpy() for k in parts[0]}
    lot = np.asarray(dataset.lot_id)
    tau = np.bincount(lot, weights=out["tau"].astype(np.float64)) / np.maximum(np.bincount(lot), 1)
    out["tau"] = tau[lot].astype(out["sigma"].dtype)
    return out


def evaluate_predictions(model, dataset, device, batch_size=256):
    """The rows of `dataset` with predicted_mu, _sigma, _tau, _log_phi and _mu_effective (m = mu + log phi)."""
    preds = predict(model, dataset, device, batch_size)
    rows = dataset.training_df
    out = rows[[c for c in KEEP if c in rows.columns]].copy().reset_index(drop=True)
    out.attrs = {}                               # pandas would copy the notes of the table with every step
    out["winner"] = rows["winner"].fillna(False).astype(bool).to_numpy()
    for name, values in preds.items():
        out[f"predicted_{name}"] = values
    return out
