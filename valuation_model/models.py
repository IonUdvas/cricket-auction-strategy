"""
The value network. For player i and team j

    log v_ij = m_ij + a_i + e_ij,     m_ij = mu_ij + log phi_ij
    a_i  ~ N(0, tau_i^2)       what all teams see in the player together
    e_ij ~ N(0, sigma_ij^2)    one team's own opinion

    NN_v    (x_i, r_i, team j)  ->  mu_ij, sigma_ij    ValueNetwork
    NN_phi  (s_ij, z_i)         ->  log phi_ij         NeedsNetwork
    NN_tau  (x_i, r_i, z_i)     ->  tau_i              SharedEffectNetwork

x_i: facts about the player, r_i: his role tags, s_ij: the five indices of the team's squad,
z_i: the three of the auction (valuation_model/scarcity.py). Money is in lakh of the reference season.
"""

import math

import torch
import torch.nn as nn


def build_mlp(input_dim, hidden_dims, dropout=0.0):
    """Linear -> ReLU (-> Dropout) for each width. Returns (module, output width)."""
    layers, dim = [], input_dim
    for width in hidden_dims:
        layers += [nn.Linear(dim, width), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        dim = width
    return nn.Sequential(*layers), dim


class ValueNetwork(nn.Module):
    """NN_v: mu and sigma of a player to a team, before the team's needs."""

    def __init__(self, player_dim, num_role_features, num_teams, embedding_dim=16, sigma_min=0.05,
                 sigma_max=1.5, mu_prior=50.0, hidden_dims=(32,), dropout=0.0):
        super().__init__()
        # Roles are tags, several per player: his role vector is the sum of the vectors of his tags.
        self.role_proj = nn.Linear(num_role_features, embedding_dim, bias=False)
        self.team_embedding = nn.Embedding(num_teams, embedding_dim)           # zeta_j
        self.network, head_dim = build_mlp(player_dim + 2 * embedding_dim, hidden_dims, dropout)
        self.mu_head = nn.Linear(head_dim, 1)
        self.sigma_head = nn.Linear(head_dim, 1)
        # A sigmoid keeps sigma inside its bounds. A clamp would have no gradient outside them.
        self.sigma_min, self.sigma_max = sigma_min, sigma_max
        # Every player starts at the same sensible price, and training moves him away from it.
        nn.init.zeros_(self.mu_head.weight)
        nn.init.constant_(self.mu_head.bias, math.log(mu_prior))
        nn.init.zeros_(self.sigma_head.weight)
        nn.init.zeros_(self.sigma_head.bias)

    def forward(self, player_features, role_features, team):
        x = torch.cat([player_features, self.role_proj(role_features), self.team_embedding(team)], dim=1)
        h = self.network(x)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(self.sigma_head(h))
        return self.mu_head(h), sigma


class NeedsNetwork(nn.Module):
    """
    NN_phi: log phi, how the team's needs and the state of the auction move a value. It starts at
    phi = 1 and stays within exp(+-max_log_phi): it adjusts a value and cannot replace it.
    """

    def __init__(self, team_state_dim, auction_state_dim, max_log_phi=1.5, hidden_dims=(32,), dropout=0.0):
        super().__init__()
        self.network, head_dim = build_mlp(team_state_dim + auction_state_dim, hidden_dims, dropout)
        self.head = nn.Linear(head_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.max_log_phi = max_log_phi

    def forward(self, team_state, auction_state):
        return self.max_log_phi * torch.tanh(self.head(self.network(torch.cat([team_state, auction_state], dim=1))))


class SharedEffectNetwork(nn.Module):
    """
    NN_tau: tau_i, how far all teams may be off together about a player. It never sees which team
    is bidding. The home-ground numbers among the player's facts do differ between teams, so tau is
    also averaged over the rows of a player (lot_average, and `predict` in valuation_model/training.py).
    """

    def __init__(self, player_dim, num_role_features, auction_state_dim, tau_max=1.5, tau_init=0.5,
                 hidden_dims=(16,), dropout=0.0):
        super().__init__()
        if not 0.0 < tau_init < tau_max:
            raise ValueError(f"tau_init must lie between 0 and tau_max={tau_max}, got {tau_init}")
        self.tau_max = float(tau_max)
        self.network, head_dim = build_mlp(player_dim + num_role_features + auction_state_dim, hidden_dims, dropout)
        self.head = nn.Linear(head_dim, 1)
        share = float(tau_init) / self.tau_max
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(share / (1.0 - share)))

    def forward(self, player_features, role_features, auction_state):
        x = torch.cat([player_features, role_features, auction_state], dim=1)
        return self.tau_max * torch.sigmoid(self.head(self.network(x)))


def lot_average(values, lot_index):
    """Each row's value replaced by the mean over the rows of its player. values (N,) or (N, 1), lot_index (N,)."""
    flat = values.reshape(-1)
    _, inverse = torch.unique(lot_index.reshape(-1), return_inverse=True)
    num_lots = int(inverse.max().item()) + 1 if inverse.numel() else 0
    total = torch.zeros(num_lots, dtype=flat.dtype, device=flat.device).index_add(0, inverse, flat)
    count = torch.zeros(num_lots, dtype=flat.dtype, device=flat.device).index_add(0, inverse, torch.ones_like(flat))
    return (total / count.clamp(min=1.0))[inverse].reshape(values.shape)


class ValuationModel(nn.Module):
    """NN_v, NN_phi and NN_tau, trained together. The names of the parts are those in the saved models."""

    def __init__(self, player_dim, team_state_dim, auction_state_dim, num_role_features, num_teams,
                 embedding_dim=16, sigma_min=0.05, sigma_max=1.5, mu_prior=50.0, max_log_phi=1.5,
                 intrinsic_hidden_dims=(32,), auction_hidden_dims=(32,), dropout=0.0,
                 tau_max=1.5, tau_init=0.5, tau_hidden_dims=(16,)):
        super().__init__()
        self.intrinsic = ValueNetwork(player_dim, num_role_features, num_teams, embedding_dim, sigma_min,
                                      sigma_max, mu_prior, intrinsic_hidden_dims, dropout)
        self.auction = NeedsNetwork(team_state_dim, auction_state_dim, max_log_phi, auction_hidden_dims, dropout)
        self.shared = SharedEffectNetwork(player_dim, num_role_features, auction_state_dim, tau_max, tau_init,
                                          tau_hidden_dims, dropout)

    @classmethod
    def from_config(cls, config, dims):
        """The `model` block of the settings plus the sizes of the inputs, which come from the data."""
        m = dict(config["model"])
        m["mu_prior"] = m.pop("mu_prior_lakh")
        return cls(**dims, **m)

    def forward(self, player_features, role_features, team, team_state, auction_state, lot_index=None):
        """
        lot_index: (N,) which rows belong to one player. Given in training, where a batch holds
        whole players; `predict` averages tau over the whole data instead.
        """
        for name, x in (("player_features", player_features), ("role_features", role_features),
                        ("team_state", team_state), ("auction_state", auction_state)):
            if not torch.isfinite(x).all():
                raise ValueError(f"{name} contains NaN or infinity")
        mu, sigma = self.intrinsic(player_features, role_features, team)
        log_phi = self.auction(team_state, auction_state)
        tau = self.shared(player_features, role_features, auction_state)
        if lot_index is not None:
            tau = lot_average(tau, lot_index)
        out = {"mu": mu, "sigma": sigma, "log_phi": log_phi, "mu_effective": mu + log_phi, "tau": tau}
        for name, x in out.items():
            if not torch.isfinite(x).all():
                raise RuntimeError(f"the network's {name} is NaN or infinite")
        return out
