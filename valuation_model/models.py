import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(input_dim, hidden_dims, dropout=0.0):
    """
    Stack of Linear -> ReLU (-> Dropout), returning (module, out_dim).

    Both towers used to hardcode their widths -- [256, 128, 64] and
    [128, 64] -- so the only way to shrink the model for a dataset
    this size was to edit the class. Depth and width are the first
    knobs you want when ~1,700 informative rows are training ~90k
    parameters, so they belong in the config.

    An empty hidden_dims is legal and gives a linear model straight
    from the feature block to the heads; that is a genuinely useful
    baseline here and is worth running before anything deeper.
    """

    layers = []
    dim = input_dim

    for width in hidden_dims:
        layers.append(nn.Linear(dim, width))
        layers.append(nn.ReLU())
        if dropout and dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        dim = width

    return nn.Sequential(*layers), dim


class IntrinsicValuationNetwork(nn.Module):

    def __init__(
        self,
        player_dim,
        num_role_features,
        num_teams,
        embedding_dim=16,
        sigma_min=0.05,
        sigma_max=1.5,
        mu_prior=50.0,
        hidden_dims=(64, 32),
        dropout=0.0,
    ):
        super().__init__()

        # A player's role is a multi-hot vector (a player can be
        # RHB *and* pace *and* death_overs_bowler *and*
        # bowling_allrounder at once) rather than one mutually
        # exclusive category, so this is a Linear projection rather
        # than an nn.Embedding lookup. Note this is a strict
        # generalization, not a behavior change for the old
        # single-role case: a Linear layer (no bias) applied to a
        # one-hot vector is mathematically identical to an embedding
        # lookup -- each column of the weight matrix is exactly the
        # "embedding" for that role/tag -- and for a multi-hot input
        # it naturally sums the tag embeddings of every active tag.
        self.role_proj = nn.Linear(
            num_role_features,
            embedding_dim,
            bias=False,
        )

        self.team_embedding = nn.Embedding(
            num_teams,
            embedding_dim
        )

        input_dim = player_dim + 2 * embedding_dim

        self.network, head_dim = build_mlp(
            input_dim,
            hidden_dims,
            dropout=dropout,
        )

        self.mu_head = nn.Linear(head_dim, 1)
        self.sigma_head = nn.Linear(head_dim, 1)

        # Bound sigma smoothly in [sigma_min, sigma_max] via a
        # sigmoid, rather than an unbounded softplus that only gets
        # clamped later inside the loss. torch.clamp has zero
        # gradient outside its range, so once raw sigma drifted past
        # the loss's clamp ceiling there was nothing pulling it back
        # down -- and nothing stopping it from growing further, since
        # doing so cost nothing once already clamped. A wide sigma
        # then makes almost any interval look plausible regardless of
        # mu, which is a cheap way to reduce loss without learning
        # accurate point valuations. Sigmoid bounding removes that
        # escape hatch structurally: sigma literally cannot leave
        # [sigma_min, sigma_max], and the gradient stays nonzero
        # everywhere (just small at the extremes), so there's always
        # some pull back toward the interior.
        self.sigma_min = sigma_min
        # sigma is the standard deviation in LOG space, so 3.0 spans
        # e^(6*3) ~= 6e7 across a 3-sigma band -- wide enough that a
        # median of 279,497 still puts real mass on an actual sale at
        # 1,575, and the interval likelihood barely notices.  That's
        # the hedging escape hatch the sigmoid bounding was meant to
        # close, just at a ceiling too high to close it: it shows up
        # as within_3sigma_band ~= 0.94 sitting next to
        # within_interval ~= 0.09.  1.5 still allows a ~8000x
        # 3-sigma band, which is ample for auction prices spanning
        # 30 lakh to 27 crore.
        self.sigma_max = sigma_max

        ############################################################
        # Anchor mu where prices actually live.
        #
        # With a zeroed final weight and the bias at log(typical
        # price), the network starts by predicting the same sensible
        # median for everyone and learns deviations from there,
        # instead of starting at whatever a random projection of the
        # feature block happens to produce and having to travel back.
        ############################################################

        nn.init.zeros_(self.mu_head.weight)
        nn.init.constant_(self.mu_head.bias, math.log(mu_prior))

        nn.init.zeros_(self.sigma_head.weight)
        nn.init.zeros_(self.sigma_head.bias)

    def forward(
        self,
        player_features,
        role_features,
        team
    ):

        a = self.role_proj(role_features)
        t = self.team_embedding(team)

        x = torch.cat(
            [player_features,a,t],
            dim=1
        )

        h = self.network(x)

        mu = self.mu_head(h)

        sigma = self.sigma_min + (
            self.sigma_max - self.sigma_min
        ) * torch.sigmoid(self.sigma_head(h))

        return mu,sigma

class AuctionAdjustmentNetwork(nn.Module):

    def __init__(
        self,
        team_state_dim,
        auction_state_dim,
        max_log_phi=1.5,
        hidden_dims=(32,),
        dropout=0.0,
        role_head=False,
        num_role_tags=12,
        role_l2=1e-3,
    ):
        super().__init__()

        input_dim = (
            team_state_dim
            + auction_state_dim
        )

        ############################################################
        # Role-coupled head (optional). The scalar correction becomes
        #
        #   log phi = max_log_phi * tanh( g0(S, A)
        #             + <h(S, A), r_role> / max(1, sum_m r_role_m) )
        #
        # where r_role is the player's 12-tag squad-construction
        # vector (ROLES in valuation_model.lookahead) and S, A the
        # team and auction state. h(S, A) is how much this team, in
        # this position, wants each role right now; the inner product
        # picks out the roles this player fills, averaged so a
        # four-tag player is not adjusted four times over. One head
        # of width 1 + 12 produces g0 and h; it is zero-initialised
        # like the scalar head, so phi starts at 1. regularization()
        # is the L2 on h's output layer.
        ############################################################
        self.role_head = bool(role_head)
        self.num_role_tags = int(num_role_tags) if self.role_head else 0
        self.role_l2 = float(role_l2)

        # 16 inputs, of which several are near-duplicates
        # (players_bought vs remaining_slots; auction_order vs
        # players_completed vs players_remaining), feeding a bounded
        # scalar correction. [128, 64] was ~11k parameters to produce
        # one number in [-1.5, 1.5].
        self.network, head_dim = build_mlp(
            input_dim,
            hidden_dims,
            dropout=dropout,
        )

        self.head = nn.Linear(head_dim, 1 + self.num_role_tags)

        ############################################################
        # log_phi is a *correction* to an intrinsic valuation, not a
        # valuation in its own right.  Two changes enforce that.
        #
        # Zero init: the model starts at phi = 1 (no adjustment) and
        # has to earn every departure from it.  Previously log_phi
        # was a random projection of remaining_purse (0..12500) and
        # auction_order (1..400), which at initialisation has a
        # spread of hundreds of nats against a target range of about
        # 12.5 -- so exp(mu + log_phi) was astronomically wrong
        # before a single gradient step, and the first thing the
        # optimiser had to do was spend its budget dragging this head
        # back toward zero.
        #
        # tanh bound: caps the adjustment at e^1.5, i.e. phi in
        # roughly [0.22, 4.5].  Team context can plausibly move a
        # valuation by a factor of a few -- a team with a full purse
        # and one slot left will overpay -- but not by a factor of
        # 100, and leaving the head unbounded let it absorb the
        # entire prediction instead of adjusting one.
        ############################################################

        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.max_log_phi = max_log_phi

    def forward(
        self,
        team_state,
        auction_state,
        role_tags=None,
    ):

        x = torch.cat(
            [team_state,auction_state],
            dim=1
        )

        out = self.head(self.network(x))

        if not self.role_head:
            return self.max_log_phi * torch.tanh(out)

        g0 = out[:, :1]
        h = out[:, 1:]
        if role_tags is None:
            # No tags supplied: the role-free part alone.
            coupling = torch.zeros_like(g0)
        else:
            r = role_tags.to(h.dtype).reshape(h.shape)
            coupling = (h * r).sum(dim=1, keepdim=True) / torch.clamp(
                r.sum(dim=1, keepdim=True), min=1.0)

        return self.max_log_phi * torch.tanh(g0 + coupling)

    def regularization(self):
        """role_l2 x squared norm of h's output layer (0 without the role head)."""
        if not self.role_head or self.role_l2 <= 0:
            return self.head.weight.new_zeros(())
        return self.role_l2 * (
            self.head.weight[1:].pow(2).sum() + self.head.bias[1:].pow(2).sum()
        )

class SharedEffectNetwork(nn.Module):
    """
    The lot-level shared-effect scale tau_i: how far the whole market
    may move for this player, the same for every team on the lot.

        tau_i = tau_max * sigmoid(h_tau(x_i))

    x_i is the player block, the role tags and the auction state: the
    inputs that describe the PLAYER and the AUCTION, never the bidding
    team (no team embedding, no team state). The player block can
    still carry a team-specific column -- the home-venue Impact
    features depend on the bidding team's grounds -- so ValuationModel
    also averages tau over the rows of each lot when it is given lot
    ids. Together these guarantee one tau per lot.

    Bounded by a sigmoid for the reason sigma is (models.py,
    IntrinsicValuationNetwork): a clamp has zero gradient outside its
    range. The head starts with zero weights and its bias at
    logit(tau_init / tau_max), so every lot begins at tau_init and the
    network has to earn any departure from it.
    """

    def __init__(
        self,
        player_dim,
        num_role_features,
        auction_state_dim,
        tau_max=1.5,
        tau_init=0.5,
        hidden_dims=(16,),
        dropout=0.0,
    ):
        super().__init__()

        if tau_max <= 0:
            raise ValueError(
                "SharedEffectNetwork needs tau_max > 0; build the model "
                "with shared_effect=False (or tau_max=0) for the "
                "independent-rows model")
        if not 0.0 < tau_init < tau_max:
            raise ValueError(
                f"tau_init must lie strictly inside (0, tau_max={tau_max}), "
                f"got {tau_init}")

        self.tau_max = float(tau_max)

        self.network, head_dim = build_mlp(
            player_dim + num_role_features + auction_state_dim,
            hidden_dims,
            dropout=dropout,
        )
        self.head = nn.Linear(head_dim, 1)

        frac = float(tau_init) / self.tau_max
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(frac / (1.0 - frac)))

    def forward(self, player_features, role_features, auction_state):
        x = torch.cat([player_features, role_features, auction_state], dim=1)
        return self.tau_max * torch.sigmoid(self.head(self.network(x)))


def lot_average(values, lot_index):
    """
    Replace each row's value by the mean over the rows of its lot.
    values (N, 1) or (N,); lot_index (N,) integer ids in any order.
    """

    flat = values.reshape(-1)
    _, inverse = torch.unique(lot_index.reshape(-1), return_inverse=True)
    num_lots = int(inverse.max().item()) + 1 if inverse.numel() else 0
    total = torch.zeros(num_lots, dtype=flat.dtype, device=flat.device)
    total = total.index_add(0, inverse, flat)
    count = torch.zeros(num_lots, dtype=flat.dtype, device=flat.device)
    count = count.index_add(0, inverse, torch.ones_like(flat))
    return (total / count.clamp(min=1.0))[inverse].reshape(values.shape)


class ValuationModel(nn.Module):

    def __init__(
        self,
        player_dim,
        team_state_dim,
        auction_state_dim,
        num_role_features,
        num_teams,
        embedding_dim=16,
        sigma_min=0.05,
        sigma_max=1.5,
        mu_prior=50.0,
        max_log_phi=1.5,
        intrinsic_hidden_dims=(64, 32),
        auction_hidden_dims=(32,),
        dropout=0.0,
        shared_effect=False,
        tau_max=1.5,
        tau_init=0.5,
        tau_hidden_dims=(16,),
        role_head=False,
        num_role_tags=12,
        role_l2=1e-3,
        state_formula=None,
    ):
        super().__init__()
        self.intrinsic = IntrinsicValuationNetwork(
            player_dim=player_dim,
            num_role_features=num_role_features,
            num_teams=num_teams,
            embedding_dim=embedding_dim,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            mu_prior=mu_prior,
            hidden_dims=intrinsic_hidden_dims,
            dropout=dropout,
        )

        self.auction = AuctionAdjustmentNetwork(
            team_state_dim=team_state_dim,
            auction_state_dim=auction_state_dim,
            max_log_phi=max_log_phi,
            hidden_dims=auction_hidden_dims,
            dropout=dropout,
            role_head=role_head,
            num_role_tags=num_role_tags,
            role_l2=role_l2,
        )

        ############################################################
        # Shared lot effect (shared + team noise). Off, or with
        # tau_max = 0, there is no tau head at all: tau is identically
        # zero, the parameter set and state_dict are exactly the old
        # model's (old checkpoints still load), and the loss reduces
        # to the independent-rows likelihood.
        ############################################################

        if state_formula:                       # needs and state as a short formula, not a network
            from valuation_model.state_formula import StateFormula
            self.auction = StateFormula(team_state_dim)

        self.shared_effect = bool(shared_effect) and float(tau_max) > 0.0
        self.tau_max = float(tau_max) if self.shared_effect else 0.0

        if self.shared_effect:
            self.shared = SharedEffectNetwork(
                player_dim=player_dim,
                num_role_features=num_role_features,
                auction_state_dim=auction_state_dim,
                tau_max=tau_max,
                tau_init=tau_init,
                hidden_dims=tau_hidden_dims,
                dropout=dropout,
            )

    @classmethod
    def from_config(cls, config, dims):
        """
        Build from the `model` block of the config plus the runtime
        dims read off the built frame.

        Every knob reaches the model through here, so a value in the
        config can no longer be quietly ignored -- which is what was
        happening to sigma_min, sigma_max, mu_prior_lakh and
        max_log_phi, all of which were in configs/default.yaml with
        explanatory comments and none of which were passed to the
        constructor by src/training.py.
        """

        model_cfg = dict(config.get("model", {}))

        return cls(
            player_dim=dims["player_dim"],
            team_state_dim=dims["team_state_dim"],
            auction_state_dim=dims["auction_state_dim"],
            num_role_features=dims["num_role_features"],
            num_teams=dims["num_teams"],
            embedding_dim=model_cfg.get("embedding_dim", 16),
            sigma_min=model_cfg.get("sigma_min", 0.05),
            sigma_max=model_cfg.get("sigma_max", 1.5),
            mu_prior=model_cfg.get("mu_prior_lakh", 50.0),
            max_log_phi=model_cfg.get("max_log_phi", 1.5),
            intrinsic_hidden_dims=tuple(
                model_cfg.get("intrinsic_hidden_dims", (64, 32))
            ),
            auction_hidden_dims=tuple(
                model_cfg.get("auction_hidden_dims", (32,))
            ),
            dropout=model_cfg.get("dropout", 0.0),
            shared_effect=model_cfg.get("shared_effect", False),
            tau_max=model_cfg.get("tau_max", 1.5),
            tau_init=model_cfg.get("tau_init", 0.5),
            tau_hidden_dims=tuple(model_cfg.get("tau_hidden_dims", (16,))),
            role_head=model_cfg.get("role_head", False),
            num_role_tags=model_cfg.get("num_role_tags", 12),
            role_l2=model_cfg.get("role_l2", 1e-3),
            state_formula=model_cfg.get("state_formula"),
        )

    # forward_and_loss and predict pass role_tags and delta_rl only to a
    # model that declares it takes them.
    accepts_role_inputs = True

    def regularization(self):
        """Penalty added to the training loss (the role head's L2)."""
        return self.auction.regularization()

    def forward_intrinsic(self, player_features, role_features, team):
        """
        (mu, sigma) of the intrinsic tower alone: the player's value to
        this team before any auction-state correction, delta_RL or
        log phi. The joint training loop freezes this between cycles
        and reads the lookahead's targets against it.
        """
        return self.intrinsic(player_features, role_features, team)

    def forward(
        self,
        player_features,
        role_features,
        team,
        team_state,
        auction_state,
        lot_index=None,
        role_tags=None,
        delta_rl=None,
    ):
        """
        role_tags : (N, 12) squad-construction tags, optional. Used by
            the role-coupled adjustment head (model.role_head); ignored
            otherwise.
        delta_rl : (N,) lookahead correction to the location, optional
            (zero when absent): mu_eff = mu + delta_rl + log phi. Set
            by the joint training loop, never learned by this model.
        lot_index : (N,) integer lot ids, optional. When given, tau is
            averaged over the rows of each lot in the batch, so a lot
            gets one tau even if a player-block column varies by team.
            Pass it whenever the batch holds whole lots (training with
            LotBatchSampler); predict() averages over the full dataset
            instead.
        """

        assert torch.isfinite(player_features).all(), "player_features contains NaN/Inf"
        assert torch.isfinite(team_state).all(), "team_state contains NaN/Inf"
        assert torch.isfinite(auction_state).all(), "auction_state contains NaN/Inf"

        assert torch.isfinite(role_features).all()
        assert torch.isfinite(team.float()).all()
    
        mu, sigma = self.intrinsic(
            player_features,
            role_features,
            team
        )
    
        log_phi = self.auction(
            team_state,
            auction_state,
            role_tags=role_tags,
        )
    
        if not torch.isfinite(mu).all():
            raise RuntimeError("mu is NaN")

        if not torch.isfinite(log_phi).all():
            raise RuntimeError("log_phi is NaN")

        if not torch.isfinite(sigma).all():
            raise RuntimeError("sigma is NaN")

        mu_effective = mu + log_phi
        if delta_rl is not None:
            delta = delta_rl.to(mu.dtype).reshape(mu.shape)
            if not torch.isfinite(delta).all():
                raise RuntimeError("delta_rl is NaN")
            mu_effective = mu_effective + delta

        if not torch.isfinite(mu_effective).all():
            raise RuntimeError("mu_effective is NaN")

        if self.shared_effect:
            tau = self.shared(player_features, role_features, auction_state)
            if lot_index is not None:
                tau = lot_average(tau, lot_index)
            if not torch.isfinite(tau).all():
                raise RuntimeError("tau is NaN")
        else:
            tau = torch.zeros_like(sigma)

        return {
            "mu": mu,
            # sigma is the TEAM-level spread: how much teams disagree
            # once the lot's market level is known.
            "sigma": sigma,
            "log_phi": log_phi,
            "delta_rl": (delta if delta_rl is not None
                         else torch.zeros_like(mu)),
            "mu_effective": mu_effective,
            # tau is the PLAYER-level spread, shared by the lot.
            "tau": tau,
            # One team's marginal value: log v ~ N(m, tau^2 + sigma^2).
            "sigma_total": torch.sqrt(sigma ** 2 + tau ** 2),
        }