"""
Stage 1: whole auctions with ten ordinary bidders, next to the real ones.

    python -m squad_rl.check_simulator --results final-results/results --steps repo-inputs/bid_increments.csv
"""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from squad_rl.config import load as load_config
from squad_rl.evaluate import play
from squad_rl.policies import Ordinary
from squad_rl.rivals import Draws
from squad_rl.simulator import Simulator
from squad_rl.tables import bid_steps, load


def compare_with_real(pool, valuation, cfg, real, n=400, seed=0):
    """One row per auction: simulated averages over n whole auctions, and the real numbers."""
    out = []
    for s in range(pool.size):
        g = torch.Generator().manual_seed(seed + s)
        draws = Draws.sample(n, pool.num_players, pool.teams, cfg.rivals, g)
        end = play(Simulator(pool, valuation, cfg), Ordinary(), torch.full((n,), s), torch.randint(pool.teams, (n,), generator=g), draws)
        L = int(pool.num_lots[s])
        price, base = end["price"][:, :L].numpy(), pool.base[s, :L].numpy()
        sold = price > 0
        r = real[real["auction_year"] == int(pool.scenarios[s].name)]
        paid = r["paid"].to_numpy(float)
        was = np.isfinite(paid)
        typical = np.array([np.median(p[q]) if q.any() else b for p, q, b in zip(price.T, sold.T, base)])
        top = lambda x: np.sort(x)[-10:].mean()
        size = end["size"].numpy()
        out.append({"auction": pool.scenarios[s].name, "mega": bool(pool.mega[s]), "players": L,
                    "sold": sold.sum(1).mean(), "sold, real": was.sum(),
                    "crore": price.sum(1).mean() / 100, "crore, real": paid[was].sum() / 100,
                    "at base": (sold & (price <= base * 1.0001)).sum() / sold.sum(), "at base, real": (paid[was] <= base[was] * 1.0001).mean(),
                    "dearest ten": np.mean([top(p) for p in price]) / 100, "dearest ten, real": top(paid[was]) / 100,
                    "price error": np.abs(np.log(typical[was] / paid[was])).mean(), "rank agreement": spearmanr(typical[was], paid[was])[0],
                    "squad below 18": (size < 18).mean(), "money left": end["purse"].numpy().sum(1).mean() / 100})
    return pd.DataFrame(out).set_index("auction")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--results", required=True)
    a.add_argument("--steps")
    a.add_argument("--auctions", type=int, default=400)
    a.add_argument("--config")
    a = a.parse_args()
    for rule in ("bar", "any"):
        cfg = load_config(a.config)
        cfg.rivals.main_case, cfg.rules.fight_rule = True, rule
        pool, valuation, real = load(a.results, cfg, steps=bid_steps(a.steps) if a.steps else None)
        print(f"\nfight rule: {rule}")
        print(compare_with_real(pool, valuation, cfg, real, a.auctions).T.to_string(float_format=lambda x: f"{x:.2f}"))
