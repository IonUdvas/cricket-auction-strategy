"""
Scaling of the inputs of the value network.

The inputs come in very different sizes: career runs in the thousands, shares between 0 and 1, a
purse of up to 12,500 lakh. Counts with a long tail go through log(1 + x), and then every column is
brought to mean 0 and spread 1. The scaling is worked out on the training rows only and applied to
the held-out auction as it is.
"""

import numpy as np


class BlockScaler:
    """
    Per-column: optional log1p compression, then z-score.

    log1p is applied to heavy-tailed non-negative count columns
    (career runs, balls, purse, auction_order) because a z-score alone
    leaves them skewed enough that a handful of Kohli-sized careers
    still dominate the first layer.  Columns already on a bounded
    scale -- rates, shares, 0/1 flags -- are z-scored only.

    The decision is made from the TRAIN distribution and then frozen,
    so a column can never be compressed in train and not in val.
    """

    def __init__(self, log_threshold=50.0):
        self.log_threshold = float(log_threshold)
        self.columns = None
        self.log_mask = None
        self.mean = None
        self.std = None

    def fit(self, frame, columns):
        self.columns = list(columns)

        raw = self._raw(frame)

        # Heavy-tailed and non-negative -> compress.  Two conditions,
        # both from percentiles rather than the max, so one outlier
        # row cannot flip a column's treatment:
        #   * large enough to matter at all (p99 above the threshold)
        #   * actually skewed (p99 far above the median) -- this is
        #     what separates bat_runs, where the top of the range is
        #     ~50x the middle, from bat_strike_rate, where a p99 of
        #     ~180 sits close to a median of ~130 and log() would
        #     only throw away resolution.
        p99 = np.nanpercentile(raw, 99, axis=0)
        p50 = np.nanpercentile(raw, 50, axis=0)
        non_negative = np.nanmin(raw, axis=0) >= 0.0

        self.log_mask = (
            non_negative
            & (p99 > self.log_threshold)
            & (p99 > 3.0 * (p50 + 1.0))
        )

        compressed = self._compress(raw)

        self.mean = np.nanmean(compressed, axis=0)
        std = np.nanstd(compressed, axis=0)

        # A column that is constant in train carries no information;
        # dividing by ~0 would turn float noise into a huge input.
        self.std = np.where(std < 1e-6, 1.0, std)

        return self

    def transform(self, frame):
        if self.columns is None:
            raise RuntimeError("BlockScaler.transform called before fit")

        raw = self._raw(frame)
        compressed = self._compress(raw)

        scaled = (compressed - self.mean) / self.std

        # Val can hold values outside anything train saw (a career
        # that kept growing, a purse size that changed).  Clip rather
        # than let one row re-scale a whole batch.
        return np.clip(scaled, -10.0, 10.0).astype(np.float32)

    def fit_transform(self, frame, columns):
        return self.fit(frame, columns).transform(frame)

    # ------------------------------------------------------------------

    def _raw(self, frame):
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise KeyError(f"scaler fit on columns absent from frame: {missing}")

        block = frame[self.columns]

        # `*_is_missing` flags mean "this metric was undefined".  A
        # left-merge miss (an unresolved playerId) leaves the whole
        # row NaN, and filling those flags with 0 asserts the metric
        # WAS observed -- the opposite of the truth.  Flags fill to 1,
        # values fill to 0.
        fill = {
            c: (1.0 if c.endswith("_is_missing") else 0.0)
            for c in self.columns
        }

        return block.fillna(fill).to_numpy(dtype=np.float64)

    def _compress(self, raw):
        out = raw.copy()
        out[:, self.log_mask] = np.log1p(
            np.clip(out[:, self.log_mask], 0.0, None)
        )
        return out


def fit_scalers(train_df):
    """Fit one BlockScaler per numeric block, on the training frame."""
    return {
        block: BlockScaler().fit(train_df, train_df.attrs[block])
        for block in (
            "player_feature_columns",
            "team_state_columns",
            "auction_state_columns",
        )
    }