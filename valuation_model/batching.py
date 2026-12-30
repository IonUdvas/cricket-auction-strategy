"""
Batches that hold whole players. The likelihood integrates one shared effect over all the bids on a
player, so his rows must never be split between two batches.
"""

import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler


def lot_ids(frame):
    """(N,) one integer per player and auction."""
    key = frame["auction_year"].astype(str) + "|" + frame["playerId"].astype(str)
    return pd.factorize(key, sort=False)[0].astype(np.int64)


class LotBatchSampler(Sampler):
    """
    Lists of rows, each a set of whole players. Every batch holds the same number of players,
    max(1, round(batch_size / average rows per player)), so batch_size is the rows per step on
    average and the number of steps per epoch is known before the training.

    drop_last: leave out the last batch of an epoch if it is smaller. Its few players would
    otherwise take a full training step; shuffling leaves out different ones each time.
    """

    def __init__(self, lot_ids, batch_size, shuffle=True, drop_last=False, generator=None):
        lot_ids = np.asarray(lot_ids)
        if lot_ids.ndim != 1 or not len(lot_ids):
            raise ValueError("lot_ids must hold one integer per row")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1")
        order = np.argsort(lot_ids, kind="stable")
        _, starts, counts = np.unique(lot_ids[order], return_index=True, return_counts=True)
        self.lots = [order[s:s + c].tolist() for s, c in zip(starts, counts)]
        self.num_lots = len(self.lots)
        self.lots_per_batch = max(1, int(round(int(batch_size) / (len(lot_ids) / self.num_lots))))
        self.shuffle, self.generator = bool(shuffle), generator
        self.drop_last = bool(drop_last) and self.num_lots >= self.lots_per_batch

    def __len__(self):
        return self.num_lots // self.lots_per_batch if self.drop_last else math.ceil(self.num_lots / self.lots_per_batch)

    def __iter__(self):
        order = torch.randperm(self.num_lots, generator=self.generator).tolist() if self.shuffle else list(range(self.num_lots))
        for b in range(len(self)):
            yield [row for lot in order[b * self.lots_per_batch:(b + 1) * self.lots_per_batch] for row in self.lots[lot]]


def lot_loader(dataset, batch_size, shuffle, drop_last=False):
    """Batches of whole players. The dataset is indexed once per batch, not once per row."""
    return DataLoader(dataset, sampler=LotBatchSampler(dataset.lot_id.numpy(), batch_size, shuffle, drop_last), batch_size=None)
