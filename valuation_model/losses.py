import math

import numpy as np
import torch
import torch.nn as nn


########################################################################
# Numerically-stable standard-normal tail machinery.
#
# The rest of this file needs log P(lower <= V < upper) for
# V ~ LogNormal(mu, sigma), i.e. log(Phi(z_upper) - Phi(z_lower)) in
# terms of standardized z-scores. The naive way -- compute Phi(z) in
# linear space, subtract, clamp to eps, then take log -- is exactly
# what silently kills gradients on badly-mispriced samples: once a
# z-score is extreme enough that Phi(z) underflows to 0.0 in float32,
# the clamp makes every sample past that point look identical to the
# loss (interval_prob == eps everywhere), so d(loss)/d(mu) is exactly
# 0 no matter how wrong the prediction is.
#
# The fix is to never materialize Phi(z) in linear space for extreme
# z. log Phi(z) is computed directly, using the standard asymptotic
# tail expansion once erfc-based evaluation would lose precision, and
# interval log-probabilities are computed via stable log-space
# subtraction (from whichever side keeps both cdf evaluations away
# from 0 or 1).
########################################################################

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_INV_SQRT2 = 0.7071067811865476  # 1 / sqrt(2)

# Below this z, erfc(-z/sqrt2) is being asked to resolve a number
# that's already ~1e-89 or smaller -- still representable in float64,
# but close enough to the edge that precision degrades before it
# underflows outright. The asymptotic series below is accurate to
# ~1e-13 (relative) by z=-20 (verified against mpmath), so it takes
# over well before that happens.
_LOG_NDTR_LOWER_THRESHOLD = -20.0


def _ndtr(z):
    """Standard normal CDF, elementwise (linear space)."""
    return 0.5 * torch.erfc(-z * _INV_SQRT2)


def _log_ndtr_asymptotic(z, series_order=6):
    """
    Asymptotic expansion of log Phi(z) for z << 0 (Mills-ratio tail
    series):

        Phi(z) ~ phi(z) / (-z) * [1 - 1/z^2 + 3/z^4 - 15/z^6 + ...]

        log Phi(z) = -z^2/2 - log(-z) - 0.5*log(2*pi) + log(series)

    This never forms Phi(z) itself, so it stays finite -- and keeps
    producing a correctly-scaled gradient -- for arbitrarily large
    |z|, unlike torch.log(Phi(z).clamp(min=eps)).
    """

    z2 = z * z
    series = torch.ones_like(z)
    term = torch.ones_like(z)
    sign = -1.0
    double_fact = 1.0

    for k in range(1, series_order + 1):
        double_fact *= (2 * k - 1)
        term = sign * double_fact / z2.pow(k)
        series = series + term
        sign = -sign

    # Defensive only: by the time this branch is reached (z past
    # _LOG_NDTR_LOWER_THRESHOLD) the series is comfortably positive;
    # this just keeps log() safe if a caller ever changes the
    # threshold without re-checking series convergence there.
    series = torch.clamp(series, min=1e-12)

    return -0.5 * z2 - torch.log(-z) - _LOG_SQRT_2PI + torch.log(series)


def log_ndtr(z, series_order=6):
    """
    Numerically stable log(Phi(z)), accurate and finite (with a
    correctly-scaled gradient) for arbitrarily large |z|.
    """

    direct_mask = z > _LOG_NDTR_LOWER_THRESHOLD

    # Route each branch's *input* through torch.where too, not just
    # the output -- otherwise the unused branch can still produce
    # inf/nan internally (e.g. 1/z^2 for z near 0 in the asymptotic
    # branch) and poison gradients even though its value is discarded.
    z_direct = torch.where(direct_mask, z, torch.full_like(z, -1.0))
    z_asym = torch.where(
        direct_mask,
        torch.full_like(z, 2.0 * _LOG_NDTR_LOWER_THRESHOLD),
        z,
    )

    direct_val = torch.log(_ndtr(z_direct))
    asym_val = _log_ndtr_asymptotic(z_asym, series_order=series_order)

    return torch.where(direct_mask, direct_val, asym_val)


def _log_diff_ndtr(z_lo, z_hi):
    """
    log(Phi(z_hi) - Phi(z_lo)) for z_lo <= z_hi, via stable log-space
    subtraction. Never forms Phi(z_hi) or Phi(z_lo) directly when
    either would underflow.
    """

    log_lo = log_ndtr(z_lo)
    log_hi = log_ndtr(z_hi)

    # log_hi >= log_lo always (Phi is increasing); clamp defensively
    # against floating-point noise right at equality.
    diff_log = torch.clamp(log_lo - log_hi, max=0.0)

    # Only bites for near-zero-width intervals (log_lo ~= log_hi);
    # bounds the result instead of ever producing log(0) = -inf.
    exp_diff = torch.clamp(torch.exp(diff_log), max=1.0 - 1e-12)

    return log_hi + torch.log1p(-exp_diff)


def interval_log_prob(mu, sigma, lower, upper, eps=1e-10, open_upper=None):
    """
    log P(lower <= V < upper) for log V ~ N(mu, sigma^2), elementwise.

    Every argument broadcasts against the others, so the same code
    scores one row (shape (N,)) or one row at K quadrature nodes
    (mu of shape (N, K) against sigma / lower / upper of shape (N, 1)).
    Pass float64: a badly-mispriced row is exactly the case where the
    z-scores get large, and that is the case that most needs a real
    gradient.

    open_upper : bool tensor or None. Where True the row is scored as
        P(V >= lower) with no upper end (the loss's open_right mode).

    The log-probability is computed from whichever side keeps both cdf
    evaluations away from a 0 or 1 that would lose precision on
    subtraction:

      - interval entirely at/below mu -> lower-tail log_ndtr directly
      - interval entirely at/above mu -> mirror onto the lower tail via
        the survival function Phi(-z)
      - interval straddles mu -> plain subtraction is already
        well-conditioned (neither cdf value is extreme)
    """

    log_lower = torch.log(lower)
    log_upper = torch.log(upper)

    z_lower = (log_lower - mu) / sigma
    z_upper = (log_upper - mu) / sigma

    mask_left = z_upper <= 0
    mask_right = z_lower >= 0

    log_prob_left = _log_diff_ndtr(z_lower, z_upper)
    log_prob_right = _log_diff_ndtr(-z_upper, -z_lower)
    log_prob_straddle = torch.log(
        torch.clamp(_ndtr(z_upper) - _ndtr(z_lower), min=eps)
    )

    log_prob = torch.where(
        mask_left,
        log_prob_left,
        torch.where(mask_right, log_prob_right, log_prob_straddle),
    )

    if open_upper is not None:
        log_prob = torch.where(open_upper.bool(), log_ndtr(-z_lower), log_prob)

    return log_prob


def _fast_interval_log_prob(mu, sigma, lower, upper, open_upper=None):
    """
    interval_log_prob for searches that need no gradient (finding a
    lot's posterior mode and bracket), on torch.special.log_ndtr. It
    agrees with interval_log_prob to rounding where both are finite,
    at a fraction of the cost; the loss itself is always computed with
    interval_log_prob.
    """

    z_lower = (torch.log(lower) - mu) / sigma
    z_upper = (torch.log(upper) - mu) / sigma
    # Mirror intervals above the mean onto the lower tail, where
    # log_ndtr keeps its precision.
    right = z_lower > 0
    a = torch.where(right, -z_upper, z_lower)
    b = torch.where(right, -z_lower, z_upper)
    log_b = torch.special.log_ndtr(b)
    log_a = torch.special.log_ndtr(a)
    diff = torch.clamp(log_a - log_b, max=0.0)
    out = log_b + torch.log1p(-torch.clamp(torch.exp(diff), max=1.0 - 1e-12))
    if open_upper is not None:
        out = torch.where(open_upper.bool(),
                          torch.special.log_ndtr(-z_lower), out)
    return out


def prepare_interval_inputs(mu, sigma, lower_bid, upper_bid,
                            sigma_min=0.05, sigma_max=3.0):
    """
    The shape and safety handling both losses apply before scoring:
    trailing singleton dims dropped, sigma clamped, bounds floored at
    1e-3 and every interval given a positive width.
    """

    # Drop a trailing singleton column, never the row dimension: a batch
    # of one row stays shape (1,).
    if mu.dim() > 1 and mu.shape[-1] == 1:
        mu = mu.squeeze(-1)
    if sigma.dim() > 1 and sigma.shape[-1] == 1:
        sigma = sigma.squeeze(-1)
    sigma = torch.clamp(sigma, min=sigma_min, max=sigma_max)

    lower_bid = torch.clamp(lower_bid, min=1e-3)
    upper_bid = torch.clamp(upper_bid, min=1e-3)
    upper_bid = torch.maximum(upper_bid, lower_bid + 1e-3)

    return mu, sigma, lower_bid, upper_bid


class IntervalCensoredLoss(nn.Module):
    """
    Unified interval likelihood loss.

    open_right (default False): a right-censored row ("right": winner,
    RTM-displaced or matched-at-top team) is scored as P(V >= lower),
    with no upper end. In an English auction the price is set by the
    runner-up, so it says the winner valued the player AT LEAST the
    price and nothing about how much more: a team that valued him at
    8 Cr and got him for 2 Cr is not evidence that his value is in
    [2, 4) Cr. The runner-up's own interval [last bid, price +
    increment) is what pins the price to the second-best valuation.
    Off by default: with no upper end the model can push mu without
    limit, which is what made training run away before. The default
    keeps every row finite; the replay engine bounds a winner by the
    most it could have bid instead (winner_upper="max_bid").

    Every observation is treated as a finite interval:

        left:      (0.01, basePrice)
        interval:  (lastBid, nextBid)
        right:     (winningBid, 2 * winningBid)

    The likelihood for every sample is:

        P(lower <= V < upper) = F(upper) - F(lower)

    where V follows a LogNormal(mu, sigma).

    Unlike a naive implementation, the log-probability is computed
    directly in log-space rather than by forming F(upper) - F(lower)
    in linear space and clamping the result away from 0. That clamp
    is a zero-gradient trap: once a sample is mispriced badly enough
    that the linear-space probability underflows, every worse
    prediction looks identical to the loss, so no gradient signal
    reaches it (26x reweighting a zero gradient is still zero).
    With this formulation, gradient magnitude keeps scaling with how
    wrong the prediction is, all the way into the deep tail.
    """

    # Scores rows independently: the training loop need not keep lots
    # together or pass tau (see SharedEffectIntervalLoss).
    needs_lots = False

    def __init__(self, eps=1e-10, open_right=False):
        super().__init__()
        self.eps = eps
        self.open_right = open_right

    def forward(
        self,
        mu,
        sigma,
        lower_bid,
        upper_bid,
        observation_type=None,  # kept for backward compatibility
        weight=None,
        open_upper=None,
    ):

        # Shapes, sigma clamp, bound floors and positive widths: shared
        # with SharedEffectIntervalLoss so the two score a row the same.
        mu, sigma, lower_bid, upper_bid = prepare_interval_inputs(
            mu, sigma, lower_bid, upper_bid,
        )

        log_prob = interval_log_prob(
            mu.double(),
            sigma.double(),
            lower_bid.double(),
            upper_bid.double(),
            eps=self.eps,
            open_upper=(
                open_upper.reshape(mu.shape)
                if self.open_right and open_upper is not None
                else None
            ),
        )

        ########################################################
        # Negative log-likelihood
        #
        # No clamp(max=...) here on purpose: that clamp was the same
        # zero-gradient trap as the linear-space one, just relocated
        # -- anything past the cap flattened back to zero gradient.
        # Runaway-update protection now lives at the optimizer step
        # (gradient-norm clipping in train_one_epoch), which bounds
        # the size of the update without ever zeroing an individual
        # sample's contribution to it.
        ########################################################

        nll = (-log_prob).to(mu.dtype)

        if weight is not None:
            loss = (nll * weight).sum() / weight.sum().clamp(min=self.eps)
        else:
            loss = nll.mean()

        ########################################################
        # Diagnostics only -- detached, not part of the loss graph.
        ########################################################

        with torch.no_grad():
            interval_prob = torch.exp(log_prob).to(mu.dtype)

        ########################################################
        # Return
        ########################################################

        return {

            ####################################################
            # Optimization target
            ####################################################

            "loss": loss,

            ####################################################
            # Overall likelihood
            ####################################################

            "likelihood": interval_prob.mean(),

            ####################################################
            # Mean negative log-likelihood
            ####################################################

            "nll": nll.mean(),

            ####################################################
            # Diagnostics
            ####################################################

            "interval_probability": interval_prob.mean(),

            "interval_loss": nll.mean(),

            ####################################################
            # Batch size
            ####################################################

            "num_samples": torch.tensor(
                float(interval_prob.numel()),
                device=interval_prob.device,
            ),
        }

########################################################################
# Shared + team noise: one random effect per lot.
#
#     log v_ij = m_ij + a_i + e_ij,   a_i ~ N(0, tau_i^2),
#                                     e_ij ~ N(0, sigma_ij^2)
#
# for lot i (one player in one auction) and team j. a_i moves every
# team's value on the lot together (the market misjudged the player);
# e_ij is the team's own disagreement once that level is known. Given
# a_i the rows of a lot are independent, so the lot's likelihood is a
# one-dimensional integral over a_i:
#
#     L_i = integral  prod_j p_ij(a)^{w_ij}  N(a; 0, tau_i^2)  da
#
#     p_ij(a) = Phi((log u_ij - m_ij - a) / sigma_ij)
#             - Phi((log l_ij - m_ij - a) / sigma_ij)
#
# tau_i = 0 puts all the prior mass at a = 0 and gives back the
# independent-rows likelihood exactly; that is the nested ablation.
########################################################################


def _gauss_hermite(num_nodes):
    """Physicists' Gauss-Hermite nodes x_k and log weights log w_k, for
    integral f(x) exp(-x^2) dx ~= sum_k w_k f(x_k)."""

    x, w = np.polynomial.hermite.hermgauss(int(num_nodes))
    return x, np.log(w)


def _lot_index(lot_index):
    """Batch-local lot ids 0..L-1 (any integer ids in, any order)."""

    lots, inverse = torch.unique(lot_index.reshape(-1), return_inverse=True)
    return inverse, int(lots.numel())


def _lot_mean(values, inverse, num_lots):
    """Mean of `values` over the rows of each lot, shape (L,)."""

    total = torch.zeros(num_lots, dtype=values.dtype, device=values.device)
    total = total.index_add(0, inverse, values)
    count = torch.zeros(num_lots, dtype=values.dtype, device=values.device)
    count = count.index_add(0, inverse, torch.ones_like(values))
    return total / count.clamp(min=1.0)


class SharedEffectIntervalLoss(nn.Module):
    """
    Interval-censored lot likelihood with a shared, lot-level random
    effect (docs: notebook-check/shared_team_noise.md, sections 2-3).

    Inputs are per row, as for IntervalCensoredLoss, plus

        tau        (N,) or (N, 1): the lot's shared-effect sd. Rows of
                   one lot should carry the same value (the model
                   averages its tau head per lot); it is averaged per
                   lot here too, so a stray per-row value cannot make
                   the integral ill-defined.
        lot_index  (N,) integer lot ids. Every row of a lot MUST be in
                   the batch (LotBatchSampler guarantees it): a lot
                   split across two batches is scored as two lots and
                   its shared effect is counted twice.

    The integral over a_i is one-dimensional, and h(a) =
    sum_j w_ij log p_ij(a) + log N(a; 0, tau^2) is CONCAVE in a: every
    p_ij(a) is the integral of a log-concave (normal) density over an
    interval, so it is log-concave, and so is the prior. Three rules:

    quadrature="bracketed" (default). Find the mode, then the interval
    around it where h is within 30 nats of its maximum -- by concavity
    a single interval (see _posterior_bracket) -- and integrate on it
    with K-point Gauss-Legendre (num_nodes, default 32):

        log L_i ~= logsumexp_k [ log g_k + log((hi - lo) / 2) + h(a_k) ]

    Everything outside the bracket is below e^-30 of the total.
    Against brute-force integration on 60 random lots (sigma 0.05 to
    1.5, tau 0.05 to 1.5, interval widths 0.02 to 1.0, 2 to 12 rows)
    the worst error is 2e-4 nats at K = 32, 6e-5 at K = 40 and 2e-6
    at K = 48 (the median is ~1e-11), against a lot NLL of several
    nats.

    quadrature="adaptive": Gauss-Hermite centred at a_hat and scaled by
    the curvature there (Liu & Pierce 1994; lme4's nAGQ). Exact for a
    near-Gaussian posterior, but an auction lot's posterior is often
    box-shaped -- outbid rows are intervals [last bid, next bid) much
    wider than a small sigma, so their product is flat between sharp
    edges -- and the curvature at the mode then describes nothing.
    The same 60 lots give errors up to 0.07 nats.

    quadrature="standard": the textbook rule, nodes at sqrt(2) tau x_k
    whatever the data say,

        log L_i ~= logsumexp_k [ log w_k - log(pi)/2
                                 + sum_j w_ij log p_ij(sqrt(2) tau_i x_k) ]

    Fine when the posterior is about as wide as the prior; with many
    narrow rows (width ~ sigma / sqrt(n_rows)) it misses the peak by
    orders of magnitude (the tests have a case 200 nats out).

    The mode and the bracket are found without gradient. The rule is
    a valid approximation for any placement of the nodes, and its
    gradient with the nodes held fixed is the gradient of the
    approximation, through m, sigma and tau (tau enters through the
    prior density).

    Normalisation (normalize="rows", default): the loss is
    -sum_i log L_i / sum_ij w_ij, i.e. per ROW rather than per lot.
    With tau = 0 that is exactly IntervalCensoredLoss's weighted mean
    -sum w log p / sum w on the same batch -- value and gradient --
    so the learning rate, the gradient clip and the reported numbers
    keep their meaning, and switching the shared effect on changes the
    likelihood and nothing else. normalize="lots" divides by the
    number of lots instead (the per-lot mean in the design note);
    the two differ by a near-constant factor (rows per lot), so the
    optimum is the same.

    With type weights w_ij != 1 this is a tempered likelihood, not an
    exact one: each row's log-probability is scaled inside the
    integral. With the default weights (all 1) it is exact.

    Lots with tau below tau_floor are scored in closed form at a = 0
    (the independent-rows likelihood), which is the exact limit and
    avoids dividing by a vanishing prior scale.
    """

    needs_lots = True

    def __init__(
        self,
        eps=1e-10,
        open_right=False,
        num_nodes=32,
        quadrature="bracketed",
        normalize="rows",
        newton_steps=8,
        grid_points=41,
        refine_points=21,
        tau_floor=1e-4,
        fast_log_prob=True,
    ):
        super().__init__()

        if quadrature not in ("bracketed", "adaptive", "standard"):
            raise ValueError(
                "quadrature must be 'bracketed', 'adaptive' or 'standard', "
                f"got {quadrature!r}")
        if normalize not in ("rows", "lots"):
            raise ValueError(
                f"normalize must be 'rows' or 'lots', got {normalize!r}")
        if int(num_nodes) < 1:
            raise ValueError("num_nodes must be at least 1")

        self.eps = eps
        self.open_right = open_right
        self.num_nodes = int(num_nodes)
        self.quadrature = quadrature
        self.normalize = normalize
        self.newton_steps = int(newton_steps)
        self.grid_points = int(grid_points)
        self.refine_points = int(refine_points)
        self.fast_log_prob = bool(fast_log_prob)
        self.tau_floor = float(tau_floor)

        xl, wl = np.polynomial.legendre.leggauss(self.num_nodes)
        self.register_buffer(
            "_gl_x", torch.tensor(xl, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_gl_log_w", torch.tensor(np.log(wl), dtype=torch.float64),
            persistent=False)

        x, log_w = _gauss_hermite(self.num_nodes)
        self.register_buffer(
            "_gh_x", torch.tensor(x, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_gh_log_w", torch.tensor(log_w, dtype=torch.float64),
            persistent=False)

    ####################################################################
    # Building blocks
    ####################################################################

    def _row_log_prob(self, a_rows, mu, sigma, lower, upper, open_upper,
                      fast=False):
        """log p_ij(a) at shifts a_rows of shape (N, K)."""

        if fast:
            return _fast_interval_log_prob(
                mu[:, None] + a_rows, sigma[:, None], lower[:, None],
                upper[:, None],
                open_upper=None if open_upper is None else open_upper[:, None])
        return interval_log_prob(
            mu[:, None] + a_rows,
            sigma[:, None],
            lower[:, None],
            upper[:, None],
            eps=self.eps,
            open_upper=None if open_upper is None else open_upper[:, None],
        )

    def _lot_data_term(self, a_lot, inverse, num_lots, w, rows, fast=False):
        """sum_j w_ij log p_ij(a) per lot, at lot shifts a_lot (L, K)."""

        log_p = self._row_log_prob(a_lot[inverse], *rows, fast=fast)
        out = torch.zeros(
            num_lots, a_lot.shape[1], dtype=log_p.dtype, device=log_p.device)
        return out.index_add(0, inverse, w[:, None] * log_p)

    @staticmethod
    def _log_prior(a, tau):
        """log N(a; 0, tau^2), tau broadcast against a."""

        return (-0.5 * (a / tau) ** 2 - torch.log(tau) - _LOG_SQRT_2PI)

    @torch.no_grad()
    def _posterior_mode(self, tau, inverse, num_lots, w, rows):
        """
        Mode a_hat and scale s_hat = (-h''(a_hat))^(-1/2) of
        h(a) = data term + log prior, per lot, without gradient.

        Grid start on [-8 tau, 8 tau], then Newton with a backtracking
        line search (a step is halved until h does not decrease), so
        a mode outside the grid -- early in training, when m is far
        from the price -- is still reached. Derivatives come from
        autograd on detached inputs: h is a sum of per-lot terms, so
        the gradient of its sum is the per-lot derivative.
        """

        rows = tuple(None if r is None else r.detach() for r in rows)
        w = w.detach()
        tau = tau.detach()

        def h_of(a):
            return (self._lot_data_term(a[:, None], inverse, num_lots, w, rows)
                    .squeeze(1)
                    + self._log_prior(a, tau))

        def derivatives(a):
            with torch.enable_grad():
                a = a.clone().requires_grad_(True)
                h = h_of(a)
                (grad,) = torch.autograd.grad(h.sum(), a, create_graph=True)
                (hess,) = torch.autograd.grad(grad.sum(), a)
            # h is concave in exact arithmetic and the prior alone
            # contributes -1/tau^2; never let rounding say otherwise.
            return h.detach(), grad.detach(), torch.minimum(
                hess.detach(), -1.0 / tau ** 2)

        grid = torch.linspace(
            -8.0, 8.0, self.grid_points, dtype=tau.dtype, device=tau.device)
        a_grid = tau[:, None] * grid[None, :]
        h_grid = (self._lot_data_term(a_grid, inverse, num_lots, w, rows)
                  + self._log_prior(a_grid, tau[:, None]))
        a_hat = a_grid.gather(1, h_grid.argmax(dim=1, keepdim=True)).squeeze(1)

        for _ in range(self.newton_steps):
            h0, grad, hess = derivatives(a_hat)
            step = torch.clamp(-grad / hess, min=-4.0 * tau, max=4.0 * tau)
            t = torch.ones_like(a_hat)
            for _ in range(20):
                worse = h_of(a_hat + t * step) < h0 - 1e-12 * h0.abs()
                if not bool(worse.any()):
                    break
                t = torch.where(worse, 0.5 * t, t)
            a_hat = a_hat + t * step
            if bool((step.abs() * t < 1e-10 * tau).all()):
                break

        _, _, hess = derivatives(a_hat)
        # The data can only sharpen the prior, so s_hat <= tau.
        s_hat = torch.minimum((-hess).rsqrt(), tau)
        return a_hat, s_hat

    @torch.no_grad()
    def _posterior_bracket(self, tau, inverse, num_lots, w, rows,
                           drop=30.0):
        """
        An interval [lo, hi] per lot outside which h(a) is more than
        `drop` nats below its maximum, so the integral outside it is
        below e^-drop of the total. No gradient.

        h is concave, so its superlevel set {h >= max h - drop} is one
        interval. Every step is one vectorised evaluation over all
        lots (a handful in total, instead of a sequential search):

          1. the mode, on a sinh-spaced grid over +-200 tau (fine near
             0, geometric far out, so a lot priced far from m early in
             training is still found), refined twice between the
             best point's neighbours -- by concavity the mode lies
             between them;
          2. h at the mode plus and minus tau * 2^(k/2),
             k = -24..16, and each side's end is the first offset
             where h falls below the cut, refined at three ratios
             between that offset and the one before it. The end then
             overshoots the exact one by at most 2^(1/8), which costs
             the Gauss-Legendre rule a little resolution and nothing
             else.

        Grid sizes: grid_points on the sinh grid, refine_points in each
        refinement; 41 + 2 x 21 + 2 x 41 + 6 evaluations per row in all
        (the first version used 61 + 2 x 41 + 2 x 81).

        The search uses _fast_interval_log_prob; only the placement of
        the nodes depends on it.
        """

        rows = tuple(None if r is None else r.detach() for r in rows)
        w = w.detach()
        tau = tau.detach()

        def h_grid(a):
            return (self._lot_data_term(a, inverse, num_lots, w, rows,
                                        fast=True)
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

    def lot_log_likelihood(
        self,
        mu,
        sigma,
        tau,
        lot_index,
        lower_bid,
        upper_bid,
        weight=None,
        open_upper=None,
    ):
        """
        log L_i per lot, float64, in the order of torch.unique(lot_index).

        Returns (log_L (L,), inverse (N,), w (N,), tau_lot (L,)).
        """

        mu, sigma, lower_bid, upper_bid = prepare_interval_inputs(
            mu, sigma, lower_bid, upper_bid,
        )
        inverse, num_lots = _lot_index(lot_index.to(mu.device))

        mu64, sigma64 = mu.double(), sigma.double()
        lower64, upper64 = lower_bid.double(), upper_bid.double()
        if self.open_right and open_upper is not None:
            open_upper = open_upper.reshape(mu.shape).bool()
        else:
            open_upper = None
        rows = (mu64, sigma64, lower64, upper64, open_upper)

        w = (torch.ones_like(mu64) if weight is None
             else weight.reshape(mu.shape).double())

        tau_lot = _lot_mean(tau.reshape(mu.shape).double(), inverse, num_lots)
        degenerate = tau_lot < self.tau_floor
        tau_safe = torch.where(
            degenerate, torch.full_like(tau_lot, 1.0), tau_lot)

        # tau = 0: the shared effect is identically zero. Only computed
        # when some lot needs it.
        any_degenerate = bool(degenerate.any())
        if any_degenerate:
            zero = torch.zeros(num_lots, 1, dtype=mu64.dtype,
                               device=mu64.device)
            log_L_indep = self._lot_data_term(
                zero, inverse, num_lots, w, rows).squeeze(1)
            if bool(degenerate.all()):
                return log_L_indep, inverse, w, tau_lot

        fast = self.fast_log_prob

        x = self._gh_x.to(mu64.device)
        log_wk = self._gh_log_w.to(mu64.device)

        if self.quadrature == "bracketed":
            lo, hi = self._posterior_bracket(
                tau_safe, inverse, num_lots, w, rows)
            half = 0.5 * (hi - lo)
            xl = self._gl_x.to(mu64.device)
            nodes = 0.5 * (hi + lo)[:, None] + half[:, None] * xl[None, :]
            log_terms = (
                self._gl_log_w.to(mu64.device)[None, :]
                + torch.log(half)[:, None]
                + self._log_prior(nodes, tau_safe[:, None])
                + self._lot_data_term(nodes, inverse, num_lots, w, rows,
                                      fast=fast)
            )
        elif self.quadrature == "adaptive":
            a_hat, s_hat = self._posterior_mode(
                tau_safe, inverse, num_lots, w, rows)
            nodes = a_hat[:, None] + math.sqrt(2.0) * s_hat[:, None] * x[None, :]
            log_terms = (
                log_wk[None, :]
                + x[None, :] ** 2
                + torch.log(math.sqrt(2.0) * s_hat)[:, None]
                + self._log_prior(nodes, tau_safe[:, None])
                + self._lot_data_term(nodes, inverse, num_lots, w, rows)
            )
        else:
            nodes = math.sqrt(2.0) * tau_safe[:, None] * x[None, :]
            log_terms = (
                log_wk[None, :]
                - 0.5 * math.log(math.pi)
                + self._lot_data_term(nodes, inverse, num_lots, w, rows)
            )

        log_L_shared = torch.logsumexp(log_terms, dim=1)
        if not any_degenerate:
            return log_L_shared, inverse, w, tau_lot
        log_L = torch.where(degenerate, log_L_indep, log_L_shared)
        return log_L, inverse, w, tau_lot

    def forward(
        self,
        mu,
        sigma,
        lower_bid,
        upper_bid,
        tau=None,
        lot_index=None,
        observation_type=None,  # kept for a uniform call signature
        weight=None,
        open_upper=None,
    ):
        if lot_index is None:
            raise ValueError(
                "SharedEffectIntervalLoss needs lot_index: the rows of one "
                "lot share a random effect, so the loss must know which "
                "rows belong together.")
        if tau is None:
            tau = torch.zeros_like(mu)

        log_L, inverse, w, tau_lot = self.lot_log_likelihood(
            mu, sigma, tau, lot_index, lower_bid, upper_bid,
            weight=weight, open_upper=open_upper,
        )

        num_lots = log_L.numel()
        num_rows = w.numel()

        if self.normalize == "rows":
            denom = w.sum().clamp(min=self.eps)
        else:
            denom = torch.tensor(float(max(num_lots, 1)), dtype=log_L.dtype,
                                 device=log_L.device)

        out_dtype = mu.dtype
        loss = (-log_L.sum() / denom).to(out_dtype)

        with torch.no_grad():
            # nll is per row so it reads on the scale of the
            # independent loss's nll (identical to it at tau = 0 with
            # unit weights).
            nll = (-log_L.sum() / max(num_rows, 1)).to(out_dtype)
            nll_lot = (-log_L.mean()).to(out_dtype)

            # Marginal per-row probability under N(m, tau^2 + sigma^2):
            # what one team's interval gets once the shared effect is
            # integrated out, the analogue of the old diagnostic.
            m, s, lo, up = prepare_interval_inputs(
                mu, sigma, lower_bid, upper_bid)
            tau_rows = tau_lot[inverse]
            s_total = torch.sqrt(s.double() ** 2 + tau_rows ** 2)
            marginal = torch.exp(_fast_interval_log_prob(
                m.double(), s_total, lo.double(), up.double(),
            )).to(out_dtype)

        return {
            "loss": loss,
            "likelihood": marginal.mean(),
            "nll": nll,
            "nll_per_lot": nll_lot,
            "interval_probability": marginal.mean(),
            "interval_loss": nll,
            "tau_mean": tau_lot.mean().to(out_dtype).detach(),
            "num_lots": torch.tensor(float(num_lots), device=log_L.device),
            "num_samples": torch.tensor(float(num_rows), device=log_L.device),
        }
