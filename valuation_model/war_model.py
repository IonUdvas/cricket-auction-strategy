"""
War-price model: will this lot turn into a bidding war, and how far will
the price go if it does?

Why a separate model
--------------------
Auction prices for squad fillers are bimodal. Over the six mini auctions
2019-2026, two thirds of the uncapped Indians sold went at base to a
single bidder, but 19% went for 5x base or more and 11% for 10x or more
(the median contested one went for 6x). A planner that budgets the
median price for the roles it still needs budgets base, keeps no money
back, and is caught out by exactly the lots that matter. So the price a
team should plan with is a mixture:

    price = base                              with prob 1 - p   (uncontested)
    price = base * exp(m + s z), z ~ N(0, 1)  with prob p       (contested)

p comes from a ridge logistic regression and (m, s) from a ridge linear
regression on the contested lots, both on features known before the lot:

    log_base            the base price (log)
    min_base_indian     an Indian player at the edition's lowest base:
                        the uncapped squad fillers, without relying on the
                        roster's capped flag (blank for 2018-2021)
    overseas
    progress            how far through the auction the lot comes
    n_eligible          teams that could bid (slot, overseas room, purse)
    needy               eligible teams still short of one of his roles
    scarcity            max over his roles of (eligible teams short of it)
                        / (players carrying it still to come, him included)
    log_rich2           log(second-largest maximum bid among the needy
                        teams / base): how far a war between the two
                        richest interested teams could go
    has_rich2           at least two needy teams
    q1, q2 (optional)   log(top and second intrinsic value among eligible
                        teams / base), from the valuation network

One specification for every edition: there is no mega/mini input. The
tables still carry a `mega` column, for grouping and for an ablation with
features=BASE_FEATURES + ("mega",). valuation_model/player_war.py adds the
player's record and the valuation network's values.

When the lookahead plans for team k, the demand and purse features are
computed from k's RIVALS only (k's own demand does not raise the price
k pays) and from the state at the current lot, never a later one.

As a price forecast for a lot that sells (two_part_forecast, fitted
with sold_only): the point forecast is the mixture's median, base when
p <= 1/2, and the war's size is base * exp(m).

Pure numpy; the normal quantile comes from the standard library.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd


BASE_FEATURES = (
    "log_base", "min_base_indian", "overseas", "progress",
    "n_eligible", "needy", "scarcity", "log_rich2", "has_rich2",
)
QUALITY_FEATURES = ("q1", "q2")

WAR_MULTIPLE = 5.0

# The same seasons as src.training.MEGA_AUCTION_SEASONS (kept here so
# this module does not import the training stack).
MEGA_AUCTION_SEASONS = frozenset({2018, 2022, 2025})

_NORMAL = NormalDist()


########################################################################
# Features
########################################################################


def lot_features(arrays, i, lots=None, exclude_team=None, mega=False,
                 use_quality=False):
    """
    Features of `lots` (default: lot i alone) as seen from the state
    before lot i. `arrays` is lookahead_replay.EditionArrays.
    exclude_team: index of a team whose own demand and purse are left
    out (the planning team).
    """
    lots = np.array([i]) if lots is None else np.asarray(lots, int)
    L = len(arrays.base)
    if len(lots) == 0:
        return pd.DataFrame(columns=list(BASE_FEATURES)
                            + (list(QUALITY_FEATURES) if use_quality else []))

    elig = arrays.eligible_now(i)[lots]                       # (J, K)
    deficit = arrays.deficit[i]                                # (K, R)
    roles = arrays.roles[lots]                                 # (J, R)
    needs = deficit > 0                                        # (K, R)
    if exclude_team is not None:
        elig = elig.copy()
        elig[:, exclude_team] = False

    overlap = (roles @ needs.T.astype(float)) > 0              # (J, K)
    needy_mask = elig & overlap
    needy = needy_mask.sum(axis=1)

    # demand for role m on lot j: eligible teams short of m
    demand = elig.astype(float) @ needs.astype(float)          # (J, R)
    supply = arrays.supply_from[lots]                          # (J, R)
    ratio = np.where(roles > 0, demand / np.maximum(supply, 1.0), 0.0)
    scarcity = ratio.max(axis=1)

    max_bid = arrays.max_bid[i]                                # (K,)
    mb = np.where(needy_mask, max_bid[None, :], -np.inf)
    mb_sorted = -np.sort(-mb, axis=1)
    second = mb_sorted[:, 1] if mb.shape[1] > 1 else np.full(len(lots), -np.inf)
    has2 = np.isfinite(second)
    base = arrays.base[lots]
    log_rich2 = np.where(has2, np.log(np.maximum(second, base) / base), 0.0)

    out = pd.DataFrame({
        "log_base": np.log(base),
        "min_base_indian": ((~arrays.overseas[lots])
                            & (base <= arrays.min_base + 1e-9)).astype(float),
        "overseas": arrays.overseas[lots].astype(float),
        "mega": float(bool(mega)),
        "progress": lots / max(L - 1, 1),
        "n_eligible": elig.sum(axis=1).astype(float),
        "needy": needy.astype(float),
        "scarcity": scarcity,
        "log_rich2": log_rich2,
        "has_rich2": has2.astype(float),
    })

    if use_quality:
        lv = np.where(elig, arrays.mu[lots], -np.inf)
        top = -np.sort(-lv, axis=1)
        lb = np.log(base)
        q1 = np.where(np.isfinite(top[:, 0]), top[:, 0] - lb, 0.0)
        q2 = (np.where(np.isfinite(top[:, 1]), top[:, 1] - lb, q1)
              if top.shape[1] > 1 else q1)
        out["q1"], out["q2"] = q1, q2
    return out


def training_table(arrays, mega=False, use_quality=False):
    """
    One row per lot, each lot's features from its own pre-sale state,
    with the outcome: contested (sold above base) and the log multiple.
    `arrays` must be built from a frame carrying auctionPrice/auctionStatus.
    """
    rows = [lot_features(arrays, i, mega=mega, use_quality=use_quality)
            for i in range(len(arrays.base))]
    feats = pd.concat(rows, ignore_index=True)
    price = arrays.price
    sold = arrays.sold
    contested = sold & (price > arrays.base * 1.0001)
    feats["contested"] = contested.astype(float)
    feats["log_multiple"] = np.where(contested,
                                     np.log(np.maximum(price, arrays.base)
                                            / arrays.base), np.nan)
    feats["sold"] = sold.astype(float)
    feats["price"] = price
    feats["base"] = arrays.base
    feats["playerId"] = arrays.player_id
    feats["auction_order"] = arrays.order
    feats["auction_year"] = arrays.year
    return feats


def tag_tables_by_edition(frame):
    """
    {auction_year: archetype tag table} from the role12_* columns the
    replay writes. With data.archetype_tags as_of a player's tags change
    from one auction to the next, so one table for all of them would give
    the older auctions tags from the future.
    """
    from input_creation_2.archetypes import ARCHETYPES

    columns = [f"role12_{a}" for a in ARCHETYPES]
    out = {}
    for year, g in frame.groupby("auction_year"):
        t = g.drop_duplicates("playerId").set_index("playerId")[columns]
        t.columns = list(ARCHETYPES)
        out[year] = t.astype(float) > 0.5
    return out


def edition_tags(tag_table, year):
    """The tag table for one edition, from one table for all or {year: table}."""
    return tag_table[year] if isinstance(tag_table, dict) else tag_table


def war_training_table(frames, tag_table, mega_years=MEGA_AUCTION_SEASONS,
                       use_quality=False, **array_kwargs):
    """
    training_table() for several editions. `frames` is one DataFrame with
    an auction_year column (split by edition) or {year: frame}. Each
    frame needs the replay's team-state columns and the outcomes
    (auctionPrice, and auctionStatus if it has one). `tag_table` is one
    table for every edition or {year: table} (tag_tables_by_edition).
    """
    from valuation_model.lookahead_replay import EditionArrays

    if isinstance(frames, pd.DataFrame):
        frames = ({y: g for y, g in frames.groupby("auction_year")}
                  if "auction_year" in frames.columns else {None: frames})
    tables = []
    for year in sorted(frames, key=lambda y: (y is None, y)):
        arr = EditionArrays(frames[year], edition_tags(tag_table, year), **array_kwargs)
        t = training_table(arr, mega=year in mega_years, use_quality=use_quality)
        if year is not None:
            t["auction_year"] = year
        tables.append(t)
    if not tables:
        raise ValueError("no editions to build the war table from")
    return pd.concat(tables, ignore_index=True)


def fit_war_model(frames, tag_table, mega_years=MEGA_AUCTION_SEASONS,
                  use_quality=False, l2=1.0, sold_only=False, **array_kwargs):
    """
    Fit a WarModel on past editions (see war_training_table). With
    use_quality the frames must carry predicted_mu from a model that did
    NOT train on those editions (rolling-origin predictions); in-sample
    predictions have seen the prices and would make q1/q2 look better
    than they are.

    sold_only: fit on sold lots alone, so p_contested is the chance a
    lot is contested GIVEN it sells -- what a price forecast for a sold
    lot needs (two_part_forecast). The default, every lot, gives the
    chance a lot on the list turns into a war, which is what a team
    planning for later lots needs (the lookahead's WarPricer).
    """
    table = war_training_table(frames, tag_table, mega_years=mega_years,
                               use_quality=use_quality, **array_kwargs)
    if sold_only:
        table = table[table["sold"] > 0]
    features = BASE_FEATURES + (QUALITY_FEATURES if use_quality else ())
    return WarModel(features=features, l2=l2).fit(table)


########################################################################
# The model
########################################################################


def _ridge_logistic(x, y, l2, iters=50):
    n, d = x.shape
    w = np.zeros(d)
    reg = np.full(d, l2)
    reg[0] = 0.0  # intercept
    for _ in range(iters):
        z = x @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = x.T @ (p - y) + reg * w
        h = (x * (p * (1 - p))[:, None]).T @ x + np.diag(reg) + 1e-9 * np.eye(d)
        step = np.linalg.solve(h, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _ridge_ols(x, y, l2):
    d = x.shape[1]
    reg = np.full(d, l2)
    reg[0] = 0.0
    return np.linalg.solve(x.T @ x + np.diag(reg), x.T @ y)


@dataclass
class WarModel:
    features: tuple = BASE_FEATURES
    l2: float = 1.0
    mean_: np.ndarray = field(default=None, repr=False)
    scale_: np.ndarray = field(default=None, repr=False)
    w_contest_: np.ndarray = field(default=None, repr=False)
    w_mult_: np.ndarray = field(default=None, repr=False)
    sd_mult_: float = None
    n_lots_: int = 0
    n_contested_: int = 0

    def _design(self, df):
        x = df[list(self.features)].to_numpy(float)
        x = (x - self.mean_) / self.scale_
        return np.hstack([np.ones((len(x), 1)), x])

    def fit(self, table):
        """table: training_table() rows (several editions concatenated)."""
        t = table.dropna(subset=list(self.features))
        x = t[list(self.features)].to_numpy(float)
        self.mean_ = x.mean(axis=0)
        self.scale_ = np.where(x.std(axis=0) > 1e-9, x.std(axis=0), 1.0)
        X = self._design(t)
        y = t["contested"].to_numpy(float)
        self.w_contest_ = _ridge_logistic(X, y, self.l2)
        c = y > 0.5
        if c.sum() < len(self.features) + 2:
            raise ValueError("too few contested lots to fit the multiple")
        ym = t.loc[c, "log_multiple"].to_numpy(float)
        self.w_mult_ = _ridge_ols(X[c], ym, self.l2)
        resid = ym - X[c] @ self.w_mult_
        self.sd_mult_ = float(np.sqrt(np.mean(resid ** 2)))
        self.n_lots_, self.n_contested_ = int(len(t)), int(c.sum())
        return self

    def predict(self, df):
        """DataFrame with p_contested, mult_mean (log), mult_sd (log)."""
        X = self._design(df)
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ self.w_contest_, -30, 30)))
        m = X @ self.w_mult_
        return pd.DataFrame({"p_contested": p, "mult_mean": m,
                             "mult_sd": np.full(len(df), self.sd_mult_)},
                            index=df.index)

    def coefficients(self):
        names = ["intercept"] + list(self.features)
        return pd.DataFrame({"contested_logit": self.w_contest_,
                             "log_multiple": self.w_mult_}, index=names)


########################################################################
# Prices from the mixture
########################################################################


def mixture_quantile(q, base, p, m, s):
    """
    The q-quantile of the planning price: base with prob 1 - p,
    base * exp(N(m, s^2)) (at least base) with prob p. Vectorised.
    """
    base = np.asarray(base, float)
    p = np.clip(np.asarray(p, float), 1e-9, 1.0)
    m = np.asarray(m, float)
    s = np.asarray(s, float)
    q = np.broadcast_to(np.asarray(q, float), base.shape)
    inner = np.clip((q - (1.0 - p)) / p, 1e-6, 1 - 1e-6)
    z = np.vectorize(_NORMAL.inv_cdf)(inner) if inner.size else inner
    war = base * np.exp(np.maximum(m + s * z, 0.0))
    return np.where(q <= 1.0 - p, base, war)


def mixture_mean(base, p, m, s):
    """
    The average planning price: base with prob 1 - p, base * exp(N(m, s^2))
    (at least base) with prob p. Prices have a long right tail, so for a lot
    likely to be contested it sits above the median; summed over lots it is
    the money the auction is expected to spend. Vectorised.
    """
    base, p, m, s = (np.asarray(v, float) for v in (base, p, m, s))
    cdf = np.vectorize(_NORMAL.cdf, otypes=[float])
    multiple = cdf(-m / s) + np.exp(m + s ** 2 / 2.0) * cdf(m / s + s)
    return base * (1.0 - p + p * multiple)


def mixture_upper_cvar(q, base, p, m, s):
    """
    The upper-tail CVaR of the planning price: its average over the most
    expensive 1 - q of its own forecast (1/(1-q) times the integral of the
    quantiles above q). A lot whose chance of a war is below 1 - q fills the
    rest of that share with the base price. The tail is the log-normal's, so
    this leans on the assumed shape far more than a quantile does.
    Vectorised.
    """
    base, p, m, s = (np.asarray(v, float) for v in (base, p, m, s))
    cdf = np.vectorize(_NORMAL.cdf, otypes=[float])
    share = 1.0 - q
    war = np.minimum(p, share)                       # war mass inside the tail
    inner = np.clip(1.0 - war / np.maximum(p, 1e-12), 0.0, 1.0 - 1e-12)
    start = np.where(inner > 0, np.vectorize(_NORMAL.inv_cdf, otypes=[float])(
        np.maximum(inner, 1e-12)), -np.inf)
    floor = -m / s                                   # below it the multiple is 1
    low = np.maximum(start, floor)
    multiple = p * (cdf(low) - cdf(start) + np.exp(m + s ** 2 / 2.0) * cdf(s - low))
    return base * (share - war + multiple) / share


HIGH_QUANTILE = 0.9     # price_high: a lot should pass it about 1 time in 10


def add_prices(out, quantile=0.8):
    """
    The prices of a forecast that holds base, p_contested, mult_mean and
    mult_sd, all read from the one mixture they describe. Changes `out`.
    """
    base = out["base"].to_numpy(float)
    p, m, s = (out[c].to_numpy(float) for c in ("p_contested", "mult_mean", "mult_sd"))
    out["war_price"] = base * np.exp(np.maximum(m, 0.0))
    out["price_median"] = mixture_quantile(0.5, base, p, m, s)
    out["price_mean"] = mixture_mean(base, p, m, s)
    out["price_high"] = mixture_quantile(HIGH_QUANTILE, base, p, m, s)
    out["price_cvar"] = mixture_upper_cvar(HIGH_QUANTILE, base, p, m, s)   # reporting only
    out["price_q"] = mixture_quantile(quantile, base, p, m, s)
    out["p_war"] = war_probability(p, m, s)
    return out


def two_part_forecast(model, table, quantile=0.8):
    """
    The two-part price forecast of every lot in `table` (training_table
    rows: the features, and base): the chance the lot is contested,
    p_contested; the war's size if it is, war_price = base * exp(m) (the
    median of the contested part, at least base); the point forecast
    price_median, the mixture's median (base when p <= 1/2: a lot is
    more likely than not to go at base); price_mean, its average;
    price_high, its 90% quantile; price_cvar, its average beyond that
    quantile (reporting only); price_q, the `quantile` quantile; and
    p_war, the chance of 5x base or more.
    """
    keep = [c for c in ("auction_year", "auction_order", "playerId", "base",
                        "price", "sold", "contested", "min_base_indian",
                        "overseas", "mega") if c in table.columns]
    return add_prices(table[keep].join(model.predict(table)), quantile)


def war_probability(p, m, s, multiple=WAR_MULTIPLE):
    """P(price >= multiple x base) under the mixture."""
    z = (np.log(multiple) - np.asarray(m, float)) / np.asarray(s, float)
    tail = 1.0 - np.vectorize(_NORMAL.cdf)(z)
    return np.asarray(p, float) * tail


def sample_prices(n, base, p, m, s, rng):
    """(n, J) price draws from the mixture."""
    base = np.asarray(base, float)
    contested = rng.random((n, len(base))) < np.asarray(p, float)[None, :]
    mult = np.exp(np.maximum(np.asarray(m)[None, :]
                             + np.asarray(s)[None, :] * rng.standard_normal((n, len(base))),
                             0.0))
    return base[None, :] * np.where(contested, mult, 1.0)


########################################################################
# Backtest
########################################################################


def _auc(score, label):
    score = np.asarray(score, float)
    label = np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    # average ranks for ties
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):
        idx = allv == v
        if idx.sum() > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def backtest(table, test_year, model=None, subset=None, quantile=0.8):
    """
    Fit on editions before `test_year`, score `test_year`. `subset` is
    an optional boolean column name (e.g. "min_base_indian") to report
    on alone. Returns (metrics dict, scored test rows).
    """
    model = model or WarModel()
    train = table[table["auction_year"] < test_year]
    test = table[table["auction_year"] == test_year].copy()
    model.fit(train)
    pred = model.predict(test)
    test = test.join(pred)
    test["p_war"] = war_probability(test["p_contested"], test["mult_mean"],
                                    test["mult_sd"])
    test["price_median"] = mixture_quantile(0.5, test["base"], test["p_contested"],
                                            test["mult_mean"], test["mult_sd"])
    test["price_q"] = mixture_quantile(quantile, test["base"], test["p_contested"],
                                       test["mult_mean"], test["mult_sd"])
    test["war"] = (test["sold"] > 0) & (test["price"] >= WAR_MULTIPLE * test["base"])

    rows = test if subset is None else test[test[subset] > 0.5]
    sold = rows[rows["sold"] > 0]
    out = {
        "test_year": test_year, "lots": int(len(rows)),
        "contested_rate": float(rows["contested"].mean()),
        "pred_contested_rate": float(rows["p_contested"].mean()),
        "auc_contested": _auc(rows["p_contested"], rows["contested"] > 0.5),
        "wars": int(rows["war"].sum()),
        "war_rate": float(rows["war"].mean()),
        "pred_war_rate": float(rows["p_war"].mean()),
        "auc_war": _auc(rows["p_war"], rows["war"]),
    }
    k = max(int(round(0.1 * len(rows))), 1)
    top = rows.nlargest(k, "p_war")
    out["war_capture_top10pct"] = (float(top["war"].sum() / rows["war"].sum())
                                   if rows["war"].sum() else float("nan"))
    if len(sold):
        out["price_q_coverage_sold"] = float((sold["price"] <= sold["price_q"] + 1e-6).mean())
        contested = sold[sold["contested"] > 0]
        if len(contested):
            pred_mult = np.exp(contested["mult_mean"])
            out["contested_median_abs_log_err"] = float(np.median(np.abs(
                np.log(contested["base"] * pred_mult / contested["price"]))))
    return out, test
