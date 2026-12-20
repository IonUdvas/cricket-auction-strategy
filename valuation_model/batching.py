"""
Batches that hold whole lots.

The shared-effect loss (losses.SharedEffectIntervalLoss) integrates one
random effect per lot over all of that lot's rows, so a lot split
across two batches would be scored as two lots with two independent
effects. LotBatchSampler draws LOTS, not rows: every batch is a set of
complete lots.

Rows per batch: lots are packed a fixed number at a time,
lots_per_batch = max(1, round(batch_size / mean rows per lot)), so the
configured batch_size keeps its meaning (rows per optimizer step, on
average) and the number of batches per epoch is fixed -- which a
training budget in optimizer steps (training.budget_steps) needs.
A greedy "pack until batch_size rows" rule would make the batch count
depend on the shuffle.
"""

import math

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Sampler


def lot_ids(frame, keys=("auction_year", "playerId")):
    """
    One integer id per lot, aligned with `frame`'s rows.

    A lot is one player in one auction, so the key is
    (auction_year, playerId) where both exist. playerId alone is used
    when there is no year column (a single-auction frame). Without
    either, every row is its own lot -- the independent-rows model --
    and that is said out loud, because a shared effect cannot be
    learned from singleton lots.
    """

    present = [k for k in keys if k in frame.columns]
    if "playerId" not in present:
        print("WARNING: no playerId column -- every row is its own lot, "
              "so a shared lot effect cannot be identified.")
        return np.arange(len(frame), dtype=np.int64)

    key = frame[present].astype(str).agg("|".join, axis=1) \
        if len(present) > 1 else frame[present[0]].astype(str)
    codes, _ = pd.factorize(key, sort=False)
    return codes.astype(np.int64)


class LotBatchSampler(Sampler):
    """
    Yields lists of row indices, each list a set of whole lots.

    lot_ids     : (N,) integer lot id per row.
    batch_size  : target rows per batch; converted to a fixed number of
                  lots per batch (see the module docstring).
    shuffle     : shuffle the lot order every epoch (rows inside a lot
                  keep their order, which does not matter to the loss).
    drop_last   : drop the final batch when it holds fewer lots than
                  the others (it would otherwise take a full optimizer
                  step on a handful of lots, review finding L4).
    generator   : torch.Generator for the shuffle. None uses torch's
                  global RNG, so set_seed() makes it reproducible.
    """

    def __init__(self, lot_ids, batch_size, shuffle=True, drop_last=False,
                 generator=None):
        lot_ids = np.asarray(lot_ids)
        if lot_ids.ndim != 1:
            raise ValueError("lot_ids must be one-dimensional")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be at least 1")

        order = np.argsort(lot_ids, kind="stable")
        uniq, starts, counts = np.unique(
            lot_ids[order], return_index=True, return_counts=True)
        self.lots = [order[s:s + c].tolist() for s, c in zip(starts, counts)]
        self.num_rows = int(len(lot_ids))
        self.num_lots = int(len(self.lots))

        mean_rows = self.num_rows / max(self.num_lots, 1)
        self.lots_per_batch = max(1, int(round(int(batch_size) / max(mean_rows, 1e-9))))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last) and self.num_lots >= self.lots_per_batch
        self.generator = generator

    def __len__(self):
        if self.num_lots == 0:
            return 0
        if self.drop_last:
            return self.num_lots // self.lots_per_batch
        return math.ceil(self.num_lots / self.lots_per_batch)

    def __iter__(self):
        if self.shuffle:
            perm = torch.randperm(self.num_lots, generator=self.generator).tolist()
        else:
            perm = list(range(self.num_lots))

        for b in range(len(self)):
            chosen = perm[b * self.lots_per_batch:(b + 1) * self.lots_per_batch]
            batch = []
            for lot in chosen:
                batch.extend(self.lots[lot])
            yield batch


def batched_loader(dataset, batch_sampler):
    """
    A DataLoader that fetches each batch with ONE fancy-index call,
    dataset[list_of_rows], instead of one __getitem__ per row followed
    by default_collate stacking every field.

    For a dataset whose fields are tensors indexed by row (the
    auction dataset sets `supports_batched_index = True`) the batches
    are identical, element for element and in the same order, to
    DataLoader(dataset, batch_sampler=batch_sampler); the per-row
    Python loop and the stack were most of a training step's time on
    a CPU. Any other dataset gets the ordinary loader.
    """

    from torch.utils.data import DataLoader

    if getattr(dataset, "supports_batched_index", False):
        return DataLoader(dataset, sampler=batch_sampler, batch_size=None)
    return DataLoader(dataset, batch_sampler=batch_sampler)


def row_batch_sampler(dataset, batch_size, shuffle, drop_last=False):
    """The batch sampler DataLoader(batch_size, shuffle, drop_last)
    builds internally, so the row order is the same."""

    from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler

    base = RandomSampler(dataset) if shuffle else SequentialSampler(dataset)
    return BatchSampler(base, batch_size=int(batch_size),
                        drop_last=bool(drop_last))
