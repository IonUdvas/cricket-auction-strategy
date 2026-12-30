"""
One fit of the value network: from the labelled rows of the earlier auctions to a trained network.

src/auction_model.py puts several of these fits together. Prices of all seasons are put in the
money of one season first: times its purse, over the purse of the season they come from.
"""

import random

import numpy as np
import pandas as pd
import torch

from input_creation_2.auction_dataset import IPLAuctionDataset
from input_creation_2.seasons import AUCTION_MAX_PURSES, PRICE_REFERENCE_SEASON
from valuation_model.batching import lot_loader
from valuation_model.models import ValuationModel
from valuation_model.scaling import fit_scalers
from valuation_model.team_shrink import attach_team_shrink, start_teams_equal
from valuation_model.training import train

# Columns in money: the labels, the base price of the war rule, and the inputs.
MONEY_COLUMNS = ("lower", "upper", "war_base", "ctx_basePrice", "last_salary", "remaining_purse")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def price_scale(frame, reference_season=PRICE_REFERENCE_SEASON):
    """(N,) what puts the money of each row's season into that of the reference season."""
    purse = frame["auction_year"].astype(int).map(AUCTION_MAX_PURSES)
    if purse.isna().any():
        raise KeyError(f"no purse for {sorted(set(frame.loc[purse.isna(), 'auction_year']))}: add the auction to input_creation_2/seasons.py")
    return (float(AUCTION_MAX_PURSES[reference_season]) / purse.astype(float)).to_numpy()


def normalise_prices(frame, scale):
    """`frame` with MONEY_COLUMNS times `scale`. basePrice and auctionPrice stay as they were paid."""
    out = frame.copy()
    for c in MONEY_COLUMNS:
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce") * scale
    out.attrs = dict(frame.attrs)
    return out


def denormalise_predictions(preds, scale):
    """Predictions back in the money of each row's own season."""
    out = preds.copy()
    for c in ("predicted_mu", "predicted_mu_effective"):
        out[c] = out[c] - np.log(scale)
    out["remaining_purse"] = out["remaining_purse"] / scale
    return out


def fill_unseen_teams(model, encoders, train_rows, new_rows):
    """
    Teams of the new auction that no earlier one had (GT and LSG in 2022) get the average of the
    trained team embeddings. Returns their names.
    """
    names = list(encoders.get_encoder("team").classes_)
    unseen = sorted(set(new_rows["team"]) - set(train_rows["team"]))
    if unseen:
        at = [names.index(t) for t in unseen]
        weight = model.intrinsic.team_embedding.weight
        with torch.no_grad():
            weight[at] = weight[[i for i in range(len(names)) if i not in at]].mean(dim=0, keepdim=True)
    return unseen


def build_optimizer(model, criterion, cfg):
    """Adam. Weight decay is for the weight matrices only, and not for biases and team embeddings."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    free = lambda n, p: p.ndim <= 1 or "embedding" in n
    groups = [{"params": [p for n, p in named if not free(n, p)], "weight_decay": cfg["weight_decay"]},
              {"params": [p for n, p in named if free(n, p)], "weight_decay": 0.0}]
    optimizer = torch.optim.Adam(groups, lr=cfg["learning_rate"])
    attach_team_shrink(optimizer, model, cfg["team_shrink"])
    rule = [p for p in criterion.parameters() if p.requires_grad]
    if rule:
        optimizer.add_param_group({"params": rule, "weight_decay": 0.0, "lr": cfg["rule_learning_rate"]})
    return optimizer


def fit(rows, new_rows, encoders, criterion, seed, cfg):
    """
    rows, new_rows: labelled rows (war_push.label_rows) of the earlier auctions and of the one to be
    forecast. Only `rows` are trained on. criterion: a WarPushLoss, whose free numbers are learned
    with the network.

    Returns {"model", "scalers", "encoders", "train_dataset", "new_dataset", "history"}.
    """
    set_seed(seed)
    rows, new_rows = (normalise_prices(f, price_scale(f)) for f in (rows, new_rows))
    used = rows[rows["observation_type"] != "unknown"]
    used.attrs = dict(rows.attrs)
    scalers = fit_scalers(used)
    train_dataset, new_dataset = (IPLAuctionDataset(f, encoders, scalers) for f in (rows, new_rows))

    size = cfg["training"]["batch_size"]
    loader = lot_loader(train_dataset, size, shuffle=True, drop_last=len(train_dataset) >= size)
    new_loader = lot_loader(new_dataset, size, shuffle=False)
    epochs = max(1, round(cfg["training"]["budget_steps"] / len(loader)))

    names = rows.attrs
    model = ValuationModel.from_config(cfg, {
        "player_dim": len(names["player_feature_columns"]), "team_state_dim": len(names["team_state_columns"]),
        "auction_state_dim": len(names["auction_state_columns"]), "num_role_features": len(names["role_columns"]),
        "num_teams": len(encoders.get_encoder("team").classes_)})
    start_teams_equal(model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion.to(device)
    print(f"{len(train_dataset)} rows, {epochs} epochs of {len(loader)} steps, "
          f"{sum(p.numel() for p in model.parameters())} weights")
    history = train(model, loader, new_loader, criterion, build_optimizer(model, criterion, cfg["training"]), device,
                    epochs, cfg["training"]["max_grad_norm"])
    unseen = fill_unseen_teams(model, encoders, train_dataset.training_df, new_dataset.training_df)
    if unseen:
        print("teams no earlier auction had, set to the average team:", ", ".join(unseen))
    return {"model": model, "scalers": scalers, "encoders": encoders, "train_dataset": train_dataset,
            "new_dataset": new_dataset, "history": history}
