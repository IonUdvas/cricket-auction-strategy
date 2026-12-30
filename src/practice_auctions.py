"""
Practice auctions for the bidding agent, built from the fitted values.

One `Edition` is one real auction as the agent plays it: its players, the teams' purses and squads
at the start, the values of the value network, and rivals who bid by the same rules as in the
forecast (valuation_model/bidding_agent.py, valuation_model/war_push.py). It also answers the
question the training asks of the agent: at which value would the best plan pay this price?

Nothing here reads a result of an auction, except `average_price` and `role_targets`, which are
worked out on the earlier auctions only.
"""

import numpy as np
import pandas as pd

from input_creation_2.archetypes import ARCHETYPE_TARGETS
from input_creation_2.seasons import AUCTION_MAX_PURSES, auction_kind
from src import training as T
from valuation_model.bidding_agent import Game, simulate_rivals
from valuation_model.needs import HELD, KINDS, NeedsEffect
from valuation_model.squads import ROLES, EditionArrays, attach_team_state
from valuation_model.training import evaluate_predictions
from valuation_model.war_push import bar_of, share_done


def without_purse(frame):
    """`frame` with the purse off the list of the value network's inputs: money belongs to the limit, not the value."""
    out = frame.copy()
    out.attrs = dict(frame.attrs)
    out.attrs["team_state_columns"] = [c for c in frame.attrs["team_state_columns"] if c != "remaining_purse"]
    return out


def average_price(train):
    """
    The penalty for an empty place, in % of the season's purse: the mean of
    the training editions' average price of a sold player.

    A place left empty is filled later by a player at base price, so it
    costs his price plus what the squad loses by having him and not the
    usual player. With worth read from prices that is
    base + (average - base) = average: leaving the place empty saves
    nothing over buying the usual player at the usual price.
    """
    sold = train[train["winner"].astype(bool) & train["auctionPrice"].notna()]
    purse = sold["auction_year"].map(lambda y: AUCTION_MAX_PURSES[int(y)])
    share = 100.0 * sold["auctionPrice"].astype(float) / purse
    return float(share.groupby(sold["auction_year"]).mean().mean())


def final_role_counts(train, tags):
    """
    One row per team and training edition: how many players of each role it
    had when the auction ended, kept players included, up to the
    ARCHETYPE_TARGETS that `<role>_needed` counts down from.
    """
    full = np.array([float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES])
    rows = []
    for year, g in train.groupby("auction_year"):
        arr = EditionArrays(g.reset_index(drop=True), tags[year])
        won = g[g["winner"].astype(bool) & g["auctionPrice"].notna()]
        lot = {o: i for i, o in enumerate(arr.order)}
        for k, team in enumerate(arr.teams):
            bought = arr.roles[[lot[o] for o in won.loc[won["team"] == team, "auction_order"]]]
            left = np.maximum(arr.deficit[0, k] - bought.sum(axis=0), 0)
            rows.append([year, team, *(full - left)])
    return pd.DataFrame(rows, columns=["auction_year", "team", *ROLES])


def role_targets(train, tags, share=0.75):
    """
    (R,) places a squad has to fill: for each role the number that at least
    `share` of the teams ended the training editions with. A role many
    teams go without asks for nobody.
    """
    counts = final_role_counts(train, tags)[list(ROLES)].to_numpy()
    return np.sort(counts, axis=0)[int(np.floor((1 - share) * (len(counts) - 1)))]


def season_frame(model, dataset, device):
    """The network's predictions on `dataset`, in the money of each row's own season, with the squads."""
    preds = evaluate_predictions(model=model, dataset=dataset, device=device)
    return attach_team_state(T.denormalise_predictions(preds, T.price_scale(dataset.training_df)), dataset.training_df)


def value_frame(result, which):
    """
    (season_frame of a fit's "train_dataset" or "new_dataset", year -> NeedsEffect of that auction).
    `predicted_mu` is mu, the value before needs; the effect gives log phi at any squad.
    """
    data, model = result[which], result["model"]
    rows = data.training_df
    frame = season_frame(model, data, next(model.parameters()).device)
    frame = frame.assign(**{c: rows[c].to_numpy(float) for c in KINDS.values()})
    years = rows["auction_year"].to_numpy()
    return frame, lambda y: NeedsEffect(model, data.scalers, rows[years == y])


class Edition:
    """
    One auction: its game, its simulated rivals, and the state behind each of its rows.
    frame, needs: value_frame's; index: this auction's rows in it; targets: role_targets;
    war: a, b, c, bar and keen learned so far.
    """

    def __init__(self, frame, tags, year, index, min_squad, war, paths, seed, targets, needs):
        self.unit = AUCTION_MAX_PURSES[int(year)] / 100.0
        self.index, self.year = index, int(year)
        f = frame.iloc[index]
        arr = EditionArrays(f.reset_index(drop=True), tags[year], min_squad_size=min_squad)
        # `<role>_needed` counts down from ARCHETYPE_TARGETS; a lower target takes the difference off.
        surplus = np.array([float(ARCHETYPE_TARGETS.get(r, 0)) for r in ROLES]) - targets
        deficit = np.maximum(arr.deficit - surplus, 0.0)
        start = dict(purse=arr.purse[0] / self.unit, slots=arr.slots[0], overseas=arr.overseas_room[0],
                     short=arr.squad_short[0], deficit=deficit[0],
                     held=np.stack([g[list(HELD)].to_numpy(float)[0] for _, g in f.sort_values("auction_order").groupby("team")]))
        done = share_done(f.drop_duplicates("auction_order").sort_values("auction_order"))
        self.game = Game(arr.base / self.unit, arr.roles, arr.overseas, arr.mu - np.log(self.unit), arr.sigma, arr.tau,
                         start, arr.reserve / self.unit, needs(self.year),
                         {**war, "c": war["c"][auction_kind(year)], "bar": bar_of(arr.base, done, war["bar"])})
        self.market = simulate_rivals(self.game, int(paths), seed)
        i = f["auction_order"].map({o: n for n, o in enumerate(arr.order)}).to_numpy()
        k = f["team"].map({t: n for n, t in enumerate(arr.teams)}).to_numpy()
        self.lot = i
        self.state = dict(purse=arr.purse[i, k] / self.unit, slots=arr.slots[i, k], overseas=arr.overseas_room[i, k],
                          short=arr.squad_short[i, k], deficit=deficit[i, k], held=f[list(HELD)].to_numpy(float))

    def values(self, agent, bids, clip):
        """(N, P) the value at which the best plan pays each of (N, P) prices, in the auction's own money."""
        return self.unit * agent.value_of_bids(self.game, self.lot, self.state, np.asarray(bids, float) / self.unit, clip)


def editions_of(frame, tags, min_squad, war, paths, seed, targets, needs):
    """An `Edition` for every auction in `frame`."""
    years = frame["auction_year"].to_numpy()
    return [Edition(frame, tags, y, np.flatnonzero(years == y), min_squad, war, paths, seed, targets, needs) for y in sorted(set(years))]
