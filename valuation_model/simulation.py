"""
The auction price simulated from the network's own distributions.

For a sold lot with eligible teams j = 1..n, the model gives each team's
log value as

    log v_j = m_j + a + e_j,   a ~ N(0, tau^2) shared by the lot,
                               e_j ~ N(0, sigma_j^2) per team.

An English auction with a reserve (the base price b) sells at
max(b, second-highest value). Per draw s:

  1. e_j^(s) for every team, then a^(s) ONCE for the lot;
  2. log v_j^(s) = m_j + a^(s) + e_j^(s);
  3. keep the draw if max_j v_j^(s) >= b (the lot sold, which we know);
  4. price^(s) = max(b, v_(2)^(s)).

The estimate is the median price over kept draws and the chance the lot
is contested is the share of kept draws with v_(2) > b.

Because a^(s) moves every team together, v_(2)^(s) = e^{a^(s)} v~_(2)^(s):
sigma (team disagreement) sets the gap between the top two bidders, and
so whether a lot is contested; tau (player level) scales the whole price.

tau = 0 draws nothing extra, so with the same generator the draws are
exactly those of the independent model (the nested ablation, with
common random numbers).
"""

import numpy as np


DEFAULT_DRAWS = 4000


def simulate_top_two(mu, sigma, tau=0.0, n_draws=DEFAULT_DRAWS, rng=None):
    """
    Log top-1 and top-2 values over draws for one lot.

    mu, sigma : (n_teams,) arrays for the ELIGIBLE teams.
    tau       : the lot's shared sd (a scalar; a per-row array is
                averaged, since the model gives one tau per lot).
    Returns (t1, t2), each (n_draws,); t2 is -inf with one team.
    """

    rng = rng if rng is not None else np.random.default_rng()
    mu = np.asarray(mu, dtype=float).reshape(-1)
    sigma = np.asarray(sigma, dtype=float).reshape(-1)
    if mu.shape != sigma.shape:
        raise ValueError("mu and sigma must have the same length")
    if len(mu) == 0:
        raise ValueError("a lot needs at least one eligible team")

    tau = float(np.mean(tau)) if np.ndim(tau) else float(tau)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError(f"tau must be a non-negative number, got {tau}")

    z = rng.standard_normal((int(n_draws), len(mu)))
    lv = mu[None, :] + sigma[None, :] * z
    if tau > 0:
        lv = lv + tau * rng.standard_normal(int(n_draws))[:, None]

    if lv.shape[1] >= 2:
        part = -np.partition(-lv, 1, axis=1)
        return part[:, 0], part[:, 1]
    return lv[:, 0], np.full(int(n_draws), -np.inf)


def price_from_top_two(t1, t2, base, offset=0.0):
    """
    (price estimate, chance contested) from one lot's draws.

    offset shifts every team's log value by -offset (a calibration
    knob, 0 by default). A lot no draw sells is priced at base with a
    zero chance of a contest.
    """

    lb = np.log(float(base))
    keep = (np.asarray(t1) - offset) >= lb
    if not keep.any():
        return float(base), 0.0
    v2 = np.asarray(t2)[keep] - offset
    price = np.where(v2 > lb, v2, lb)
    return float(np.exp(np.median(price))), float(np.mean(v2 > lb))


def simulate_lot_price(mu, sigma, base, tau=0.0, n_draws=DEFAULT_DRAWS,
                       rng=None, offset=0.0):
    """simulate_top_two then price_from_top_two, for one lot."""

    t1, t2 = simulate_top_two(mu, sigma, tau=tau, n_draws=n_draws, rng=rng)
    return price_from_top_two(t1, t2, base, offset=offset)
