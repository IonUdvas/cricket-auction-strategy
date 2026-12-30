"""The rows of the table as the tensors the value network is trained on."""

import numpy as np
import torch
from torch.utils.data import Dataset

from valuation_model.batching import lot_ids
from valuation_model.war_push import COLUMNS as WAR_COLUMNS


class IPLAuctionDataset(Dataset):
    """
    One row per player and team. `training_df` names its inputs in attrs (player_feature_columns,
    team_state_columns, auction_state_columns, role_columns) and has the columns of
    valuation_model/war_push.py. scalers: fit_scalers of the training rows, for held-out rows too.
    Indexing with a list of rows gives a whole batch at once.
    """

    def __init__(self, training_df, encoder_manager, scalers):
        # "unknown": a team that could not bid. Its silence says nothing about a value.
        rows = training_df[training_df["observation_type"] != "unknown"].reset_index(drop=True)
        rows.attrs = dict(training_df.attrs)
        self.training_df, self.scalers = rows, scalers
        self.role_columns = rows.attrs["role_columns"]

        lower, upper = (rows[c].to_numpy(dtype=np.float64) for c in ("lower", "upper"))
        bad = ~np.isfinite(lower) | ~np.isfinite(upper) | (upper <= lower) | (lower <= 0)
        if bad.any():
            raise ValueError(f"{int(bad.sum())} of {len(rows)} rows have no usable interval of bids. The first ones:\n"
                             f"{rows.loc[bad, ['playerName', 'team', 'observation_type', 'lower', 'upper']].head(10)}")

        number = lambda a: torch.tensor(a, dtype=torch.float32)
        block = lambda name: number(scalers[name].transform(rows))
        self.lot_id = torch.tensor(lot_ids(rows), dtype=torch.long)
        self.fields = {
            "player_features": block("player_feature_columns"),
            "team_state": block("team_state_columns"),
            "auction_state": block("auction_state_columns"),
            "role_features": number(rows[self.role_columns].fillna(0).to_numpy(dtype=np.float32)),
            "team": torch.tensor(encoder_manager.get_encoder("team").transform(rows["team"]).values, dtype=torch.long),
            "war": number(rows[WAR_COLUMNS].to_numpy(float)),
            "lower_bid": number(lower),
            "upper_bid": number(upper),
            "lot_id": self.lot_id,
        }

    def __len__(self):
        return len(self.training_df)

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.fields.items()}
