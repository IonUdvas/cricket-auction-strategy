"""Puts the parts together. Everything that differs between made-up and real auctions is decided here."""

from squad_rl.observe import Observer
from squad_rl.reward import Reward
from squad_rl.standins import make_pool


def build(cfg, pool=None, valuation=None, **stand_in):
    """pool, valuation, observer and reward. Give a pool and a valuation to use your own."""
    if (pool is None) != (valuation is None):
        raise ValueError("give both a pool and a valuation, or neither")
    if pool is None:
        pool, valuation = make_pool(cfg, **stand_in)
    return pool, valuation, Observer(pool, cfg.rules, cfg.score).bind(valuation), Reward(pool, cfg)
