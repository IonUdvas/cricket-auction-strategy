import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from input_creation_2.archetypes import ARCHETYPES
from valuation_model.batching import lot_ids
from valuation_model.war_push import COLUMNS as WAR_COLUMNS


def cap_weight_ratio(weights, max_ratio):
    """Clip weights to max_ratio x their minimum, then rescale to mean 1."""
    if max_ratio is None:
        return weights
    if max_ratio < 1:
        raise ValueError(f"max_weight_ratio must be >= 1, got {max_ratio}")
    w = np.asarray(weights, dtype=np.float64)
    w = np.minimum(w, w.min() * float(max_ratio))
    return w / w.mean()


class IPLAuctionDataset(Dataset):

    def __init__(
        self,
        training_df,
        encoder_manager,
        scalers=None,
        weighting="balanced",
        max_weight_ratio=None,
        type_weights=None,
    ):
        """
        scalers : dict of BlockScaler, keyed by attrs group name, as
                  returned by valuation_model.scaling.fit_scalers.
                  Fit on the TRAIN frame and passed to both datasets.
                  None keeps the old raw-feature behaviour, which is
                  only ever right for a smoke test -- see scaling.py.

        max_weight_ratio : float or None. Caps the balanced weights so
            the largest is at most this multiple of the smallest, then
            rescales them to mean 1. The uncapped scheme reaches ~27x
            between the rarest and the commonest stratum, which lets a
            few dozen rows steer each epoch (review finding L8). None
            (default) keeps the uncapped weights; 10 is the ablation.

        weighting : "balanced", "uniform" or "type".

            "type" weights each row by its observation type alone,
            from `type_weights` (e.g. {"left": 1, "interval": 4,
            "right": 4}; a missing type gets 1), rescaled to mean 1.
            Unlike "balanced" it does not look at the price, so a
            row's weight does not depend on its label beyond its type,
            and one number (how much an informative row counts against
            a never-bid one) can be chosen on earlier editions.

            "balanced" is the class-balanced scheme documented below
            and is what training wants.

            "uniform" gives every row weight 1.0, and is what a
            VALIDATION set wants. The balanced weights are derived
            from price brackets cut on each dataset's OWN interval
            midpoints -- and for a winner the interval is [P, kP), so
            the bracket is a function of the label. Applying them to
            the validation set makes the reported "validation NLL" a
            label-reweighted quantity whose weights are refitted on
            every split, which has two consequences worth knowing
            before quoting it:

              1. It is not comparable across editions. A 182-sale
                 mega auction and a 77-sale small one produce
                 different strata and therefore different weights, so
                 2.51 on one and 2.66 on the other are not two
                 measurements of the same thing.

              2. Early stopping is driven by it. The epoch chosen is
                 the epoch that minimises a reweighting of the
                 validation labels, not the validation likelihood.

            That is a large part of why validation NLL has ranked
            configurations differently from every point-estimate
            metric. Set training.valid_loss_weighting: uniform in the
            config to score and stop on the plain held-out likelihood
            instead.
        """

        if weighting not in ("balanced", "uniform", "type"):
            raise ValueError(
                f"weighting must be 'balanced', 'uniform' or 'type', got "
                f"{weighting!r}"
            )
        self.weighting = weighting

        self.training_df = training_df.copy()

        ########################################################
        # Drop rows with no real signal.
        #
        # "unknown" rows (e.g. every non-retaining team on a
        # retained player) have lower=NaN, upper=NaN by design --
        # they mean "we don't know this team's valuation", not
        # "this team valued the player near zero". Keeping them
        # and fillna(0)-ing the bounds would silently turn every
        # one of these into a fake (0.001, 0.002) interval, which
        # trains the model to think most team/player pairs are
        # worthless. So they're excluded here, before any tensors
        # are built.
        ########################################################

        self.training_df = (
            self.training_df[
                self.training_df["observation_type"] != "unknown"
            ]
            .reset_index(drop=True)
        )

        self.encoder_manager = encoder_manager

        ########################################################
        # Column groups
        ########################################################

        self.player_feature_columns = (
            training_df.attrs["player_feature_columns"]
        )

        self.team_state_columns = (
            training_df.attrs["team_state_columns"]
        )

        self.auction_state_columns = (
            training_df.attrs["auction_state_columns"]
        )

        ########################################################
        # Numerical Features
        ########################################################

        self.scalers = scalers

        def numeric_block(columns, scaler_key):
            """
            Scaled when a fitted scaler is supplied, raw otherwise.

            Raw is kept only so an unscaled run stays reproducible for
            comparison; it is not a supported training path.  The
            feature blocks span career totals in the thousands,
            purses up to 12500 and rates in [0, 1] all at once, and an
            nn.Linear reads that as "the biggest column is the only
            column".
            """
            if scalers is not None:
                return scalers[scaler_key].transform(self.training_df)

            fill = {
                c: (1.0 if c.endswith("_is_missing") else 0.0)
                for c in columns
            }

            return (
                self.training_df[columns]
                .fillna(fill)
                .to_numpy(dtype=np.float32)
            )

        self.player_features = torch.tensor(
            numeric_block(
                self.player_feature_columns,
                "player_feature_columns",
            ),
            dtype=torch.float32,
        )

        self.team_state = torch.tensor(
            numeric_block(
                self.team_state_columns,
                "team_state_columns",
            ),
            dtype=torch.float32,
        )

        self.auction_state = torch.tensor(
            numeric_block(
                self.auction_state_columns,
                "auction_state_columns",
            ),
            dtype=torch.float32,
        )

        ########################################################
        # Encoded categorical inputs
        ########################################################

        self.team = torch.tensor(

            self.encoder_manager
            .get_encoder("team")
            .transform(
                self.training_df["team"]
            )
            .values,

            dtype=torch.long,
        )

        self.role_columns = (
            training_df.attrs["role_columns"]
        )

        self.role_features = torch.tensor(

            self.training_df[
                self.role_columns
            ]
            .fillna(0)
            .to_numpy(dtype=np.float32),

            dtype=torch.float32,
        )

        self.observation_type = torch.tensor(

            self.encoder_manager
            .get_encoder("observation_type")
            .transform(
                self.training_df["observation_type"]
            )
            .values,

            dtype=torch.long,
        )

        # Right-censored rows, for the loss's optional open_right mode
        # (off by default; see valuation_model/losses.py). The replay
        # engine writes right_censored: under winner_upper="split" only
        # an uncontested win is open-ended; otherwise every right row
        # is, which is what a frame without the column falls back to.
        if "right_censored" in self.training_df.columns:
            open_rows = (
                self.training_df["right_censored"]
                .fillna(False).astype(bool).to_numpy()
            )
        else:
            open_rows = (
                self.training_df["observation_type"] == "right"
            ).to_numpy()
        self.open_upper = torch.tensor(open_rows, dtype=torch.bool)

        # The player's 12 squad-construction tags (ROLES in
        # valuation_model.lookahead), for the role-coupled adjustment
        # head. Zeros when the frame was built without the archetype
        # table, which reduces that head to its role-free part.
        self.role12_columns = [f"role12_{tag}" for tag in ARCHETYPES]
        if all(c in self.training_df.columns for c in self.role12_columns):
            role12 = (
                self.training_df[self.role12_columns]
                .fillna(0).to_numpy(dtype=np.float32)
            )
        else:
            role12 = np.zeros(
                (len(self.training_df), len(self.role12_columns)),
                dtype=np.float32,
            )
        self.role12 = torch.tensor(role12, dtype=torch.float32)

        # The lookahead's correction to the location, delta_RL, set by
        # the joint training loop (src.joint_training) between cycles:
        # mu_eff = mu + delta_rl + log phi. Zero until then.
        self.delta_rl = torch.zeros(len(self.training_df),
                                    dtype=torch.float32)

        ########################################################
        # Class-balanced sample weights
        #
        # "left" (never-bid) rows are typically the large majority
        # -- every team that didn't bid on a player gets one -- so
        # an unweighted mean loss mostly teaches the model "most
        # team/player pairs are worth very little".
        #
        # Balancing by observation_type alone still leaves a
        # second imbalance inside "right"/"interval": a handful of
        # marquee, high-price sales get outvoted by many
        # ordinary-priced ones of the *same* type, so the model
        # keeps regressing expensive players toward the pack.
        #
        # So weights are stratified on the *joint* key
        # (observation_type, price_bracket) rather than type alone.
        # This is deliberately NOT type_weight * price_weight --
        # multiplying two independently-balanced weights would let
        # a rare-type + rare-price row (e.g. one very expensive
        # winner) dominate a whole batch. Balancing the compound
        # key directly keeps every (type, price bracket) bucket
        # contributing equally, without that runaway effect.
        ########################################################

        if self.weighting == "type":
            tw = {str(k): float(v) for k, v in (type_weights or {}).items()}
            if any(v <= 0 for v in tw.values()):
                raise ValueError(f"type_weights must be positive, got {tw}")
            weights = (self.training_df["observation_type"].astype(str)
                       .map(lambda t: tw.get(t, 1.0))
                       .to_numpy(dtype=np.float64))
            if len(weights):
                weights = weights / weights.mean()
            self.sample_weight = torch.tensor(
                weights.astype(np.float32), dtype=torch.float32)
        elif self.weighting == "uniform":
            # Every row counts once. See the docstring: the balanced
            # weights below are cut on label-derived price brackets,
            # which is right for training and wrong for scoring.
            self.sample_weight = torch.ones(
                len(self.training_df), dtype=torch.float32
            )
        else:
            log_midpoint = np.log(
                np.clip(
                    (
                        self.training_df["lower"].to_numpy(dtype=np.float64)
                        + self.training_df["upper"].to_numpy(dtype=np.float64)
                    )
                    / 2.0,
                    1e-3,
                    None,
                )
            )

            num_price_bins = 6

            def _bin_within_type(group):
                try:
                    return pd.qcut(
                        group,
                        q=num_price_bins,
                        labels=False,
                        duplicates="drop",
                    )
                except (ValueError, IndexError):
                    # Too few rows/unique values in this observation_type
                    # to form quantile bins (e.g. a small validation
                    # split) -- collapse to a single price bracket for
                    # that type.
                    return pd.Series(
                        np.zeros(len(group), dtype=int),
                        index=group.index,
                    )

            price_bin = (
                pd.Series(log_midpoint, index=self.training_df.index)
                .groupby(self.training_df["observation_type"])
                .transform(_bin_within_type)
            )

            strata = (
                self.training_df["observation_type"].astype(str)
                + "_"
                + pd.Series(price_bin, index=self.training_df.index).astype(str)
            )

            strata_counts = strata.value_counts()

            num_strata = len(strata_counts)
            total_rows = len(self.training_df)

            strata_weight = {
                key: total_rows / (num_strata * count)
                for key, count in strata_counts.items()
            }

            weights = strata.map(strata_weight).to_numpy(dtype=np.float64)
            if max_weight_ratio is not None and len(weights):
                weights = cap_weight_ratio(weights, max_weight_ratio)

            self.sample_weight = torch.tensor(
                weights.astype(np.float32),
                dtype=torch.float32,
            )

        ########################################################
        # Targets
        ########################################################

        ########################################################
        # Bounds are NOT filled.
        #
        # fillna(0) here was the last line of defence that stopped a
        # broken interval from ever being visible: a losing-bidder row
        # whose upper bound the replay engine could not determine
        # arrived as NaN, became 0, and the loss then clamped it up to
        # lower + 1e-3 -- a label asserting that team's valuation to
        # three decimal places, carrying a huge NLL, on a row that
        # should not have existed at all.
        #
        # "unknown" rows are already gone by this point, so anything
        # still NaN is a genuine defect upstream and should be fixed
        # there, not papered over here.
        ########################################################

        lower = self.training_df["lower"].to_numpy(dtype=np.float64)
        upper = (
            self.training_df["upper"]
            .replace(np.inf, np.finfo(np.float32).max)
            .to_numpy(dtype=np.float64)
        )

        bad = (
            ~np.isfinite(lower)
            | ~np.isfinite(upper)
            | (upper <= lower)
            | (lower <= 0)
        )

        if bad.any():
            offenders = (
                self.training_df.loc[
                    bad, ["playerName", "team", "observation_type"]
                ]
                .assign(lower=lower[bad], upper=upper[bad])
                .head(10)
            )
            raise ValueError(
                f"{int(bad.sum())} of {len(self.training_df)} rows have an "
                f"unusable (lower, upper) interval. These used to be "
                f"silently filled with 0. First offenders:\n{offenders}"
            )

        # What valuation_model/war_push.py reads of a row; zeros when the frame has none of it.
        get = lambda c: self.training_df[c].to_numpy(float) if c in self.training_df else np.zeros(len(lower))
        self.war = torch.tensor(np.stack([get(c) for c in WAR_COLUMNS], axis=1), dtype=torch.float32)
        self.lower_bid = torch.tensor(lower, dtype=torch.float32)
        self.upper_bid = torch.tensor(upper, dtype=torch.float32)

        ########################################################
        # Useful metadata
        ########################################################

        ########################################################
        # Lot id: one player in one auction. The shared-effect loss
        # integrates one random effect over all of a lot's rows, and
        # LotBatchSampler keeps those rows in one batch.
        ########################################################

        self.lot_id = torch.tensor(
            lot_ids(self.training_df), dtype=torch.long)

        self.winner = torch.tensor(

            self.training_df["winner"]
            .fillna(False)
            .astype(bool)
            .to_numpy(),

            dtype=torch.bool,
        )

    # Every field is a tensor indexed by row, so dataset[list_of_rows]
    # returns a whole batch in one call (valuation_model.batching.
    # batched_loader); __getitem__ needs no change for that.
    supports_batched_index = True

    def set_delta_rl(self, values):
        """
        Replace delta_RL, one value per row in frame order (array-like
        or tensor). NaN and +-inf are read as 0, i.e. no correction.
        """
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if len(values) != len(self.training_df):
            raise ValueError(
                f"delta_rl has {len(values)} values for "
                f"{len(self.training_df)} rows")
        values = np.where(np.isfinite(values), values, 0.0)
        self.delta_rl = torch.tensor(values, dtype=torch.float32)

    def __len__(self):

        return len(self.training_df)

    def __getitem__(self, idx):

        return {

            ####################################################
            # Numerical inputs
            ####################################################

            "player_features":
                self.player_features[idx],

            "team_state":
                self.team_state[idx],

            "auction_state":
                self.auction_state[idx],

            ####################################################
            # Categorical inputs
            ####################################################

            "team":
                self.team[idx],

            "role_features":
                self.role_features[idx],

            "role12":
                self.role12[idx],

            "delta_rl":
                self.delta_rl[idx],

            ####################################################
            # Targets
            ####################################################

            "war":
                self.war[idx],

            "lower_bid":
                self.lower_bid[idx],

            "upper_bid":
                self.upper_bid[idx],

            "observation_type":
                self.observation_type[idx],

            "open_upper":
                self.open_upper[idx],

            "weight":
                self.sample_weight[idx],

            ####################################################
            # Metadata
            ####################################################

            "winner":
                self.winner[idx],

            "lot_id":
                self.lot_id[idx],
        }