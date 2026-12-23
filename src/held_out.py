"""
Out-of-sample network predictions for every training edition.

A model stacked on the valuation network (valuation_model/player_war.py)
needs, on its own training rows, values from a network that did not train
on them. For each training edition, train_from_prepared runs once with that
edition held out and predicts it. The report edition's predictions come
from the usual fit on every training edition.
"""

from __future__ import annotations

import pandas as pd

ID_COLUMNS = ("playerId", "auction_year", "auction_order")


def with_lot_ids(result):
    """A fit's val_predictions with the ids a lot is keyed by."""
    p = result["val_predictions"].copy()
    source = result["val_dataset"].training_df
    if len(p) != len(source):
        raise ValueError("predictions are not aligned with the dataset")
    for c in ID_COLUMNS:
        p[c] = source[c].to_numpy()
    return p


def hold_out(prepared, year):
    """`prepared` with training edition `year` as the validation split and
    the other training editions to train on. The report edition is dropped."""
    train_df, _, encoder_manager, role_columns = prepared
    mask = (train_df["auction_year"] == year).to_numpy()
    if not mask.any() or mask.all():
        raise ValueError(f"cannot hold out {year}: training editions are "
                         f"{sorted(train_df['auction_year'].unique())}")
    parts = []
    for m in (~mask, mask):
        part = train_df[m].reset_index(drop=True)
        part.attrs = dict(train_df.attrs)
        parts.append(part)
    return parts[0], parts[1], encoder_manager, role_columns


def held_out_predictions(prepared, year, seed=None):
    """Predictions for training edition `year` from a fit without it, under
    the current src.training config."""
    from src.training import train_from_prepared
    return with_lot_ids(train_from_prepared(hold_out(prepared, year), seed=seed))


def all_held_out_predictions(prepared, seed=None):
    """held_out_predictions for every training edition, in one frame."""
    years = sorted(prepared[0]["auction_year"].unique())
    return pd.concat([held_out_predictions(prepared, y, seed) for y in years],
                     ignore_index=True)
