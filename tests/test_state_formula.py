"""The needs-and-state formula: same number in a simulated auction as on a recorded row, and the signs it promises."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from valuation_model.needs import HELD, ROLES, TARGETS
from valuation_model.scaling import BlockScaler
from valuation_model.state_formula import FormulaEffect, StateFormula, with_terms

NAMES = ["gap", "overseas_used"]


def frame(lots=6, teams=4, seed=0):
    """A small auction whose state columns are worked out from the squads, as the replay engine does."""
    rng = np.random.default_rng(seed)
    tags = np.zeros((lots, len(ROLES)))
    tags[np.arange(lots), rng.integers(0, len(ROLES) - 1, lots)] = 1
    overseas = rng.integers(0, 2, lots)
    rows = []
    for i in range(lots):
        held = rng.integers(0, 6, (teams, len(HELD)))
        slots = rng.integers(1, 10, teams)
        own = tags[i] > 0
        demand = ((slots[:, None] > 0) & (held[:, :len(ROLES)] < TARGETS)).sum(0)
        for k in range(teams):
            rows.append({"auction_order": i + 1, "team": f"T{k}", "role": "BATTER", "isPlayerOverseas": overseas[i],
                         "overseas_bought": int(rng.integers(0, 8)), "remaining_slots": slots[k],
                         "players_completed": i, "players_remaining": lots - i - 1,
                         "focus_team_needed_max": np.maximum(TARGETS - held[k, :len(ROLES)], 0)[own].max(),
                         "focus_demand_max": demand[own].max(), "focus_substitutes_remaining": lots - i,
                         **{f"role12_{r}": tags[i, j] for j, r in enumerate(ROLES)},
                         **{f"{r}_demand": demand[j] for j, r in enumerate(ROLES)}, **dict(zip(HELD, held[k]))})
    f = pd.DataFrame(rows)
    f.attrs["team_state_columns"] = ["remaining_slots"]
    return with_terms(f, NAMES)


@pytest.fixture
def setup():
    f = frame()
    scaler = BlockScaler().fit(f, f.attrs["team_state_columns"])
    formula = StateFormula(len(NAMES))
    formula.raw.data = torch.tensor([0.03, -0.05])
    model = SimpleNamespace(auction=formula)
    return f, scaler, formula, FormulaEffect(model, {"team_state_columns": scaler}, f)


def test_simulated_squad_equals_recorded_row(setup):
    f, scaler, formula, effect = setup
    recorded = formula(torch.tensor(scaler.transform(f)), None)[:, 0].detach().numpy()
    for i, (_, g) in enumerate(f.groupby("auction_order")):
        out = effect(i, g.remaining_slots, 8 - g.overseas_bought, g[list(HELD)].to_numpy(float),
                     g[[f"{r}_demand" for r in ROLES]].to_numpy(float))
        np.testing.assert_allclose(out, recorded[g.index], atol=1e-6)


def test_coefficients_are_on_the_terms_themselves(setup):
    f, scaler, formula, _ = setup
    z = f[scaler.columns].to_numpy(float)
    b = np.array(list(formula.coefficients(scaler).values()))
    x = formula(torch.tensor(scaler.transform(f)), None)[:, 0].detach().numpy()
    np.testing.assert_allclose(x - x.mean(), (z @ b) - (z @ b).mean(), atol=1e-6)


def test_overseas_places_do_not_touch_indian_players(setup):
    f, _, _, effect = setup
    lots = f.drop_duplicates("auction_order")
    held = np.zeros((2, len(HELD)))
    demand = np.ones((2, len(ROLES)))
    for i, foreign in enumerate(lots["isPlayerOverseas"]):
        few, many = effect(i, [5, 5], [8, 1], held, demand)
        assert (many < few) if foreign else (many == few)
