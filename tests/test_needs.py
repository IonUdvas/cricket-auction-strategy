"""phi at simulated squads: the same number the network gives a recorded row."""

import numpy as np
import pandas as pd
import pytest
import torch

from input_creation_2.archetypes import (
    archetype_demand, focus_features, pool_archetype_counts, scarcity, tags_for,
    team_archetype_features)
from valuation_model.bidding_agent import Agent, Game, simulate_rivals
from valuation_model.lookahead import NUM_ROLES, ROLES
from valuation_model.models import ValuationModel
from valuation_model.needs import HELD, KINDS, TARGETS, NeedsEffect, wants
from valuation_model.scaling import BlockScaler

TEAMS, LOTS = ("A", "B", "C"), 10


def auction(seed=0):
    """Rows as the replay engine writes them, from its own functions; the
    buyer of each lot is random."""
    rng = np.random.default_rng(seed)
    ids = [f"p{i}" for i in range(LOTS)]
    tags = pd.DataFrame(rng.random((LOTS, NUM_ROLES)) < 0.2, columns=list(ROLES), index=ids)
    tags["untagged"] = ~tags.drop(columns="untagged").any(axis=1)
    kinds = rng.choice(list(KINDS), LOTS)
    held = {t: {c: int(rng.integers(0, 4)) for c in HELD} | dict(
        players_bought=12, remaining_slots=13, overseas_bought=int(rng.integers(0, 6)),
        remaining_purse=1e4) for t in TEAMS}
    rows = []
    for i, pid in enumerate(ids):
        pool, demand = pool_archetype_counts(ids[i:], tags), archetype_demand(held)
        lack = scarcity(pool, demand)
        for t in TEAMS:
            rows.append({
                "auction_order": i + 1, "team": t, "playerId": pid, "role": kinds[i], **held[t],
                **team_archetype_features(held[t]),
                **focus_features(tags_for(tags, pid), held[t], pool, demand, ids[i:], tags),
                **{f"role12_{r}": float(tags.loc[pid, r]) for r in ROLES},
                "players_completed": i, "players_remaining": LOTS - i,
                **{f"{r}_remaining": pool[r] for r in ROLES},
                **{f"{r}_demand": demand[r] for r in ROLES},
                **{f"{r}_scarcity": lack[r] for r in ROLES}})
        s = held[rng.choice(TEAMS)]
        s["players_bought"] += 1
        s["remaining_slots"] -= 1
        s[KINDS[kinds[i]]] += 1
        for r in tags_for(tags, pid):
            s[f"{r}_bought"] += 1
    return pd.DataFrame(rows)


def fitted(rows, seed=0, state=True):
    """A network with random weights, and scalers, for the state inputs."""
    team = ["players_bought", "remaining_slots", "overseas_bought", *HELD,
            *(f"{r}_needed" for r in ROLES), *(c for c in rows if c.startswith("focus_"))]
    room = ["auction_order", "players_completed", "players_remaining",
            *(f"{r}_{k}" for k in ("remaining", "demand", "scarcity") for r in ROLES)]
    if not state:
        team, room = [], []
    torch.manual_seed(seed)
    model = ValuationModel(player_dim=1, team_state_dim=len(team), auction_state_dim=len(room),
                           num_role_features=1, num_teams=3, auction_hidden_dims=(8,), dropout=0.5)
    torch.nn.init.normal_(model.auction.head.weight, std=0.5)
    if not state:
        return model.eval(), None
    scalers = {"team_state_columns": BlockScaler().fit(rows, team),
               "auction_state_columns": BlockScaler().fit(rows, room)}
    return model.eval(), scalers


def network_phi(model, scalers, rows):
    with torch.no_grad():
        return model.auction(*(torch.tensor(scalers[k].transform(rows)) for k in (
            "team_state_columns", "auction_state_columns")))[:, 0].numpy()


def test_phi_of_a_recorded_squad_is_the_networks_own():
    rows = auction()
    model, scalers = fitted(rows)
    want = network_phi(model, scalers, rows)
    assert want.std() > 0.05
    assert np.allclose(NeedsEffect(model, scalers, rows).recorded(rows), want, atol=1e-6)


def test_phi_uses_the_weights_and_scaling_of_the_fit_on_another_auction():
    model, scalers = fitted(auction(0))
    rows = auction(5)
    assert np.allclose(NeedsEffect(model, scalers, rows).recorded(rows),
                       network_phi(model, scalers, rows), atol=1e-6)


def test_without_state_inputs_every_squad_gets_the_same_phi():
    rows = auction()
    model, _ = fitted(rows, state=False)
    empty = BlockScaler()
    empty.columns, empty.log_mask, empty.mean, empty.std = [], np.zeros(0, bool), np.zeros(0), np.ones(0)
    effect = NeedsEffect(model, {"team_state_columns": empty, "auction_state_columns": empty}, rows)
    assert np.ptp(effect.recorded(rows)) == 0


def test_an_input_without_a_rule_is_refused():
    rows = auction().assign(rival_money=1.0)
    model, scalers = fitted(rows)
    scalers["team_state_columns"].columns[0] = "rival_money"
    with pytest.raises(NotImplementedError, match="rival_money"):
        NeedsEffect(model, scalers, rows)


def played(effect):
    L, K = LOTS, len(TEAMS)
    mu, sigma = np.full((L, K), np.log(4.0)), np.full((L, K), 0.4)
    start = dict(purse=np.full(K, 60.0), slots=np.full(K, 13.0), overseas=np.full(K, 4.0),
                 short=np.full(K, 6.0), deficit=np.tile(TARGETS, (K, 1)),
                 held=np.zeros((K, len(HELD))))
    return Game(np.ones(L), effect.roles, np.zeros(L), mu, sigma, np.zeros(L), mu, sigma,
                np.zeros(L), start, 0.0, effect, effect)


def test_the_simulated_market_follows_the_squads():
    rows = auction()
    effect = NeedsEffect(*fitted(rows), rows)
    g = played(effect)
    log, _, _ = simulate_rivals(g, 50)
    # Squads grow by exactly the players bought.
    bought = log["slots"][0] - log["slots"][-1]
    assert np.allclose(log["held"][-1][..., NUM_ROLES:].sum(-1), bought)
    # The expected bid is the location at the squads held, lot by lot.
    i, path, k = 6, 3, 1
    demand = wants(log["slots"][i], log["held"][i]).sum(axis=1)
    phi = effect(i, log["slots"][i][:, k], log["overseas"][i][:, k], log["held"][i][:, k], demand)
    assert phi.std() > 0
    assert g.expected[i, k] == pytest.approx(np.log(4.0) + phi.mean(), abs=1e-5)


def test_the_agent_values_a_player_at_the_squad_it_holds():
    rows = auction()
    effect = NeedsEffect(*fitted(rows), rows)
    g = played(effect)
    g.sigma = np.zeros_like(g.sigma)
    g.price = (g.price[0] - 5, *g.price[1:])         # rivals too low to matter: it buys at base
    market = simulate_rivals(g, 20)
    seen = []

    class Watched:
        gives = effect.gives

        def __call__(self, i, slots, overseas, held, demand):
            out = effect(i, slots, overseas, held, demand)
            seen.append((i, np.array(slots), np.array(held), np.array(demand), out))
            return out

    g.needs = Watched()
    out = Agent(NUM_ROLES, np.zeros(NUM_ROLES), 0.0).play(g, market, 64)
    late = next(s for s in seen if s[0] == LOTS - 1)
    # Held players are counted as they are bought, and the team itself is
    # among those that still want a role exactly when it does.
    assert np.allclose(late[2][:, NUM_ROLES:].sum(1), 13 - late[1])
    assert (late[3] >= wants(late[1], late[2])).all()
    assert len({round(v, 6) for v in late[4]}) > 1 and np.isfinite(out["total"]).all()


def test_the_scarcity_index_follows_the_squads():
    from valuation_model.scarcity import AUCTION, TEAM, with_scarcity
    rows = auction(3).assign(auction_year=2020, isPlayerOverseas=lambda f: (f["auction_order"] % 2).astype(float))
    value = np.random.default_rng(1).normal(size=LOTS)[rows["auction_order"] - 1]
    plain, rows = with_scarcity(rows), with_scarcity(rows, value)
    assert np.allclose(plain["worth_scarcity"], plain["focus_scarcity_max"])          # everyone counts 1: teams over players
    assert (rows["worth_scarcity"] >= plain["worth_scarcity"] - 1e-9).all() and (rows["worth_scarcity"] > plain["worth_scarcity"]).any()
    torch.manual_seed(0)
    model = ValuationModel(player_dim=1, team_state_dim=len(TEAM), auction_state_dim=len(AUCTION), num_role_features=1, num_teams=3,
                           auction_hidden_dims=(8,)).eval()
    torch.nn.init.normal_(model.auction.head.weight, std=0.5)
    scalers = {"team_state_columns": BlockScaler().fit(rows, TEAM), "auction_state_columns": BlockScaler().fit(rows, AUCTION)}
    assert np.allclose(NeedsEffect(model, scalers, rows).recorded(rows), network_phi(model, scalers, rows), atol=1e-5)


def test_a_better_player_still_to_come_counts_as_one_and_a_weaker_one_as_less():
    from valuation_model.scarcity import worth_left
    left = worth_left(np.ones((3, 1)), np.log([2.0, 1.0, 4.0]))
    assert np.allclose(left[:, 0], [1 + 0.5 + 1, 1 + 1, 1])
