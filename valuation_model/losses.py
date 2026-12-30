"""
How likely the bids are under the value network.

A recorded bid says that the value of a team lies in an interval [l, u). For player i

    log v_ij = m_ij + a_i + e_ij,   a_i ~ N(0, tau_i^2) shared by all teams,  e_ij ~ N(0, sigma_ij^2)

Given a_i the teams are independent, so the likelihood of all the bids on him is one integral:

    Lambda_i = integral  prod_j p_ij(a)  N(a; 0, tau_i^2)  da
    p_ij(a)  = Phi((log u_ij - m_ij - a) / sigma_ij) - Phi((log l_ij - m_ij - a) / sigma_ij)

Everything is worked out in logs. Forming Phi first and taking the log afterwards rounds a badly
wrong forecast to 0, where the loss has no gradient and the network stops learning from it.
"""

import math

import numpy as np
import torch
import torch.nn as nn


_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def interval_log_prob(mu, sigma, lower, upper):
    """
    log P(lower <= v < upper) for log v ~ N(mu, sigma^2). All arguments broadcast; pass float64.
    An interval above the middle is mirrored onto the lower tail, where log Phi keeps its precision,
    so the result and its gradient stay right however far off the forecast is.
    """
    z_lower, z_upper = (torch.log(lower) - mu) / sigma, (torch.log(upper) - mu) / sigma
    right = z_lower > 0
    a, b = torch.where(right, -z_upper, z_lower), torch.where(right, -z_lower, z_upper)
    log_b, log_a = torch.special.log_ndtr(b), torch.special.log_ndtr(a)
    diff = torch.clamp(log_a - log_b, max=0.0)
    return log_b + torch.log1p(-torch.clamp(torch.exp(diff), max=1.0 - 1e-12))


def prepare_interval_inputs(mu, sigma, lower_bid, upper_bid, sigma_min=0.05, sigma_max=3.0):
    """Flat shapes, sigma inside its bounds, bids of at least 1e-3 and intervals with some width."""
    # Only a trailing column of one goes: a batch of one row keeps the shape (1,).
    mu, sigma = (x.squeeze(-1) if x.dim() > 1 and x.shape[-1] == 1 else x for x in (mu, sigma))
    lower_bid, upper_bid = lower_bid.clamp(min=1e-3), upper_bid.clamp(min=1e-3)
    return mu, sigma.clamp(min=sigma_min, max=sigma_max), lower_bid, torch.maximum(upper_bid, lower_bid + 1e-3)


def _lot_mean(values, inverse, num_lots):
    """Mean of `values` over the rows of each player, shape (L,)."""
    total = torch.zeros(num_lots, dtype=values.dtype, device=values.device).index_add(0, inverse, values)
    count = torch.zeros(num_lots, dtype=values.dtype, device=values.device).index_add(0, inverse, torch.ones_like(values))
    return total / count.clamp(min=1.0)


class SharedEffectLikelihood(nn.Module):
    """
    log Lambda_i for every player of a batch. Every row of a player must be in the batch
    (valuation_model/batching.py), or his shared effect would be counted twice.

    h(a) = sum_j log p_ij(a) + log N(a; 0, tau^2) is concave: each p_ij(a) is the integral of
    a normal density over an interval. So the part of the line where h is within 30 of its maximum
    is one interval, everything outside it is below e^-30 of the total, and the integral over it is
    done with K-point Gauss-Legendre. Against brute force on 60 random players the worst error is
    2e-4 nats at K = 32. The interval is found without gradient: the rule holds wherever the points
    are, and m, sigma and tau get their gradient through h at those points.

    Players with tau below tau_floor are scored at a = 0, the exact limit.
    """

    def __init__(self, num_nodes=32, grid_points=41, refine_points=21, tau_floor=1e-4):
        super().__init__()
        self.tau_floor = float(tau_floor)
        self.grid_points, self.refine_points = int(grid_points), int(refine_points)
        x, w = np.polynomial.legendre.leggauss(int(num_nodes))
        self.register_buffer("_x", torch.tensor(x, dtype=torch.float64), persistent=False)
        self.register_buffer("_log_w", torch.tensor(np.log(w), dtype=torch.float64), persistent=False)

    def _lot_data_term(self, a_lot, inverse, num_lots, rows):
        """sum_j log p_ij(a) per player, at shifts a_lot (L, K)."""
        mu, sigma, lower, upper = (r[:, None] for r in rows)
        log_p = interval_log_prob(mu + a_lot[inverse], sigma, lower, upper)
        out = torch.zeros(num_lots, a_lot.shape[1], dtype=log_p.dtype, device=log_p.device)
        return out.index_add(0, inverse, log_p)

    @staticmethod
    def _log_prior(a, tau):
        return -0.5 * (a / tau) ** 2 - torch.log(tau) - _LOG_SQRT_2PI

    @torch.no_grad()
    def _posterior_bracket(self, tau, inverse, num_lots, rows, drop=30.0):
        """
        (lo, hi) per player: outside it h is more than `drop` below its maximum. No gradient.

          1. the mode, on a sinh-spaced grid over +-200 tau (fine near 0, coarse far out, so a
             player priced far from m early in training is still found), refined twice between
             the neighbours of the best point: h is concave, so the mode lies there;
          2. h at the mode +- tau 2^(k/2), k = -24..16. Each end is the first offset where h is
             below the cut, refined at three ratios, so it overshoots by at most 2^(1/8).
        """
        rows = tuple(r.detach() for r in rows)
        tau = tau.detach()

        def h_grid(a):
            return (self._lot_data_term(a, inverse, num_lots, rows)
                    + self._log_prior(a, tau[:, None]))

        dev, dt = tau.device, tau.dtype
        reach = math.asinh(200.0)
        g = torch.sinh(torch.linspace(-reach, reach, self.grid_points,
                                      dtype=dt, device=dev))
        a = tau[:, None] * g[None, :]
        frac = torch.linspace(0.0, 1.0, self.refine_points, dtype=dt,
                              device=dev)[None, :]
        for _ in range(2):
            h = h_grid(a)
            best = h.argmax(dim=1, keepdim=True)
            left = a.gather(1, (best - 1).clamp(min=0))
            right = a.gather(1, (best + 1).clamp(max=a.shape[1] - 1))
            a = left + (right - left) * frac
        h = h_grid(a)
        best = h.argmax(dim=1, keepdim=True)
        mode = a.gather(1, best)
        h_max = h.gather(1, best)

        # Offsets tau * 2^(k/2), k = -24..16, both sides in one call.
        k = torch.arange(-24, 17, dtype=dt, device=dev)
        offsets = tau[:, None] * torch.pow(2.0, k / 2.0)[None, :]
        n_off = offsets.shape[1]
        cut = h_max - drop
        h_both = h_grid(torch.cat([mode + offsets, mode - offsets], dim=1))
        below = h_both < cut
        coarse = []
        for side in (0, 1):
            b = below[:, side * n_off:(side + 1) * n_off]
            # first offset below the cut; the largest if (impossibly)
            # none is, since the prior alone falls 0.5 * 256^2 nats.
            first = torch.where(
                b.any(dim=1),
                b.float().argmax(dim=1),
                torch.full_like(b[:, 0], n_off - 1, dtype=torch.long),
            )
            coarse.append(offsets.gather(1, first[:, None]))
        # Refine each end between the last offset above the cut and the
        # first below it, at ratios 2^(-3/8), 2^(-1/4), 2^(-1/8) of the
        # latter: the end then overshoots by at most 2^(1/8).
        ratio = torch.pow(2.0, torch.tensor([-3.0, -2.0, -1.0], dtype=dt,
                                            device=dev) / 8.0)[None, :]
        fine = [c * ratio for c in coarse]
        h_fine = h_grid(torch.cat([mode + fine[0], mode - fine[1]], dim=1))
        ends = []
        for side, sign in ((0, 1.0), (1, -1.0)):
            b = h_fine[:, 3 * side:3 * side + 3] < cut
            cand = torch.cat([fine[side], coarse[side]], dim=1)
            b = torch.cat([b, torch.ones_like(b[:, :1])], dim=1)
            end = cand.gather(1, b.float().argmax(dim=1, keepdim=True))
            ends.append(mode.squeeze(1) + sign * end.squeeze(1))
        hi, lo = ends
        return lo, hi

    def lot_log_likelihood(self, mu, sigma, tau, lot_index, lower_bid, upper_bid):
        """(L,) log Lambda, in the order of torch.unique(lot_index), in float64."""
        mu, sigma, lower_bid, upper_bid = prepare_interval_inputs(mu, sigma, lower_bid, upper_bid)
        lots, inverse = torch.unique(lot_index.to(mu.device).reshape(-1), return_inverse=True)
        num_lots = int(lots.numel())
        rows = (mu.double(), sigma.double(), lower_bid.double(), upper_bid.double())
        tau_lot = _lot_mean(tau.reshape(mu.shape).double(), inverse, num_lots)

        none = tau_lot < self.tau_floor
        if bool(none.any()):
            zero = torch.zeros(num_lots, 1, dtype=torch.float64, device=mu.device)
            independent = self._lot_data_term(zero, inverse, num_lots, rows).squeeze(1)
            if bool(none.all()):
                return independent
        tau_safe = torch.where(none, torch.ones_like(tau_lot), tau_lot)

        lo, hi = self._posterior_bracket(tau_safe, inverse, num_lots, rows)
        half = 0.5 * (hi - lo)
        nodes = 0.5 * (hi + lo)[:, None] + half[:, None] * self._x.to(mu.device)[None, :]
        log_terms = (self._log_w.to(mu.device)[None, :] + torch.log(half)[:, None]
                     + self._log_prior(nodes, tau_safe[:, None])
                     + self._lot_data_term(nodes, inverse, num_lots, rows))
        out = torch.logsumexp(log_terms, dim=1)
        if bool(none.any()):
            out = torch.where(none, independent, out)
        return out
