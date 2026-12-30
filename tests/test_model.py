"""The settings, and the whole model from rows to forecast on a small made-up table (tests/toy.py)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from input_creation_2.seasons import AUCTION_DATES, AUCTION_MAX_PURSES
from src import auction_model, auction_model_explain as explain, auction_model_report as report, auction_model_run as run, settings, training
from tests.toy import INCREMENTS, table

QUICK = {"paths": 10, "iterations": 2, "episodes": 50}


# ---- settings -------------------------------------------------------------

def test_the_settings_of_the_model():
    cfg = settings.load()
    assert cfg["agent"]["money_weight"] == 0.5 and cfg["training"]["budget_steps"] == 4500 and cfg["data"]["min_squad_size"] == 18
    changed = settings.load({"model": {"dropout": 0.2}}, agent={"money_weight": 1.0}, steps=10)
    assert (changed["model"]["dropout"], changed["agent"]["money_weight"], changed["training"]["budget_steps"]) == (0.2, 1.0, 10)
    assert settings.load() == cfg


def test_a_setting_the_code_does_not_know_stops_the_run():
    with pytest.raises(ValueError, match="penalties"):
        settings.load(agent={"penalties": 1})
    # A name that saved runs carry is accepted with the value the code now always uses, and only with it.
    assert settings.load({"data": {"edition_context": False}}) == settings.load()
    with pytest.raises(ValueError, match="edition_context"):
        settings.load({"data": {"edition_context": True}})


# ---- one fit --------------------------------------------------------------

def test_prices_go_to_the_money_of_one_season_and_back():
    f = pd.DataFrame({"auction_year": [2018, 2026], "lower": 100.0, "upper": 200.0, "last_salary": 50.0, "basePrice": 20.0})
    scale = training.price_scale(f)
    assert scale.tolist() == pytest.approx([AUCTION_MAX_PURSES[2026] / AUCTION_MAX_PURSES[2018], 1.0])
    n = training.normalise_prices(f, scale)
    assert n["lower"].tolist() == pytest.approx([100 * scale[0], 100]) and n["basePrice"].tolist() == [20, 20]
    preds = pd.DataFrame({"predicted_mu": np.log(150 * scale), "predicted_mu_effective": np.log(150 * scale), "remaining_purse": 1000 * scale})
    back = training.denormalise_predictions(preds, scale)
    assert np.allclose(np.exp(back["predicted_mu"]), 150) and np.allclose(back["remaining_purse"], 1000)
    with pytest.raises(KeyError):
        training.price_scale(f.assign(auction_year=1999))


def test_every_auction_is_filed_under_its_season():
    # Two auctions were held in 2018 and two in 2022, so the year of the date would mix them up.
    years = pd.Series({s: pd.Timestamp(d).year for s, d in AUCTION_DATES.items()})
    assert years.duplicated().any() and ((years == years.index) | (years == years.index - 1)).all()


def test_a_new_team_starts_as_the_average_team():
    model = torch.nn.Module()
    model.intrinsic = torch.nn.Module()
    model.intrinsic.team_embedding = torch.nn.Embedding(4, 3)
    weight = model.intrinsic.team_embedding.weight.detach().clone()
    *_, encoders, _ = table()                                      # CSK, GT, MI, RCB
    rows = lambda *teams: pd.DataFrame({"team": teams})
    assert training.fill_unseen_teams(model, encoders, rows("CSK", "RCB"), rows("CSK", "GT", "MI")) == ["GT", "MI"]
    after = model.intrinsic.team_embedding.weight.detach()
    assert torch.allclose(after[[1, 2]], (weight[0] + weight[3]) / 2) and torch.equal(after[[0, 3]], weight[[0, 3]])


# ---- the whole model ------------------------------------------------------

@pytest.fixture(scope="module")
def cfg():
    torch.set_num_threads(1)
    return settings.load(agent=QUICK, steps=30)


@pytest.fixture(scope="module")
def prepared():
    return table()


@pytest.fixture(scope="module")
def fit(prepared, cfg):
    return auction_model.train(prepared, 0, cfg)


def test_the_same_seed_gives_the_same_model(prepared, cfg, fit):
    again = auction_model.train(prepared, 0, cfg)
    assert again["numbers"] == fit["numbers"]
    pd.testing.assert_frame_equal(again["teams"], fit["teams"])


def test_a_saved_model_forecasts_what_its_training_did(prepared, cfg, fit):
    saved = {k: fit[k] for k in ("numbers", "first", "model", "scalers", "agent")}
    pd.testing.assert_frame_equal(auction_model.forecast(saved, prepared, 0, cfg), fit["teams"])


def test_from_a_fit_to_forecast_and_explanation(prepared, cfg, fit):
    increments = INCREMENTS.assign(season=2024)
    fits = {(2024, 0): {**fit, "job": (2024, 0)}}
    players, teams = report.forecast_all(fits, [2024], increments=increments, draws=100)
    assert players["auction_order"].tolist() == list(range(1, 21)) and teams.groupby("auction_order").size().between(3, 4).all()
    assert (players["low"] <= players["typical"]).all() and (players["typical"] <= players["high"]).all() and (players["typical"] >= players["base"]).all()
    assert players[["chance_sold", "chance_war"]].stack().between(0, 1).all()
    net = explain.networks(fits, prepared, cfg, [2024])[2024, 0]     # rebuilt from its weights, it gives the values its training saved
    need = explain.need_and_bid(fits, {(2024, 0): net}, prepared, cfg).iloc[0]
    assert (1 + need["value %"] / 100) * (1 + need["plan %"] / 100) == pytest.approx(1 + need["limit %"] / 100)
    parts, start = explain.shapley(net, times=2)
    assert np.allclose(parts.sum(axis=1) + start, net.value())


def test_a_run_of_several_fits(tmp_path, prepared):
    import pickle
    (tmp_path / "prep.pkl").write_bytes(pickle.dumps(prepared))
    (tmp_path / "change.json").write_text(json.dumps({"agent": QUICK}))
    run.run_all(tmp_path, [(2024, 0), (2024, 1)], steps=5, at_a_time=2)
    fits = {j: pickle.loads((tmp_path / "fits" / f"{run.name_of(j)}.pkl").read_bytes()) for j in ((2024, 0), (2024, 1))}
    assert fits[2024, 1]["job"] == (2024, 1) and fits[2024, 1]["steps"] == 5
    assert run.settings_of(tmp_path)["agent"]["paths"] == 10
    run.run_all(tmp_path, [(2024, 0)], steps=5)                    # already there
    run.save_models(fits, tmp_path / "models", run.settings_of(tmp_path, 5))
    models, cfg = run.load_models(tmp_path / "models")
    assert set(models) == set(fits) and "teams" not in models[2024, 0]
    pd.testing.assert_frame_equal(run.forecast_with(models, prepared, cfg)[2024, 1]["teams"], fits[2024, 1]["teams"])


def test_the_summary_of_a_table_shows_another_input(prepared):
    from src.table import differences, summary
    before, new, *rest = prepared
    changed = new.copy()
    changed.attrs = dict(new.attrs)
    column = new.attrs["player_feature_columns"][0]
    changed.loc[0, column] = changed.loc[0, column] + 1.0
    assert differences(summary(prepared), summary(prepared)) == []
    assert differences(summary(prepared), summary((before, changed, *rest))) == [column]


# ---- nothing of the auction being forecast --------------------------------

def with_other_outcomes(rows, seed=0):
    """The held-out auction with every bid, price and buyer replaced. What was known before each player stays."""
    rng, out = np.random.default_rng(seed), rows.copy()
    out.attrs = dict(rows.attrs)
    known, lot = (rows["observation_type"] != "unknown").to_numpy(), pd.factorize(rows["auction_order"])[0]
    sold, price = (rng.random(lot.max() + 1) < 0.6)[lot], rows["basePrice"].to_numpy() * rng.uniform(1, 40, lot.max() + 1)[lot]
    bid = known & sold & (rng.random(len(rows)) < 0.4)
    winner = np.zeros(len(rows), bool)
    winner[rows[bid].drop_duplicates("auction_order").index] = True
    out["auctionPrice"], out["auctionStatus"], out["winner"] = np.where(sold, price, np.nan), np.where(sold, "SOLD", "UNSOLD"), winner
    out["lower"] = np.where(bid, price * np.where(winner, 1, 0.8), np.where(known, 0.01, np.nan))
    out["upper"] = np.where(winner, 4 * price, np.where(bid, price * 1.1, np.where(known, rows["basePrice"], np.nan)))
    out["observation_type"] = np.select([winner, bid, known], ["right", "interval", "left"], "unknown")
    return out.assign(last_bid=out["lower"].where(bid), playsForTeam=None)


OUTCOMES = {"auctionPrice", "observation_type", "winner", "lower", "upper", "hands"}


def test_no_outcome_of_the_auction_enters_its_forecast(prepared, cfg, fit):
    before, new, *rest = prepared
    other = auction_model.train((before, with_other_outcomes(new), *rest), 0, cfg)
    assert other["numbers"] == fit["numbers"]
    kept = [c for c in fit["teams"] if c not in OUTCOMES]
    pd.testing.assert_frame_equal(other["teams"][kept], fit["teams"][kept])
