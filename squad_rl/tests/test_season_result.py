"""The balls of a real season: scaled down when there are too many, filled by backups and then a weak player when there are too few."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from squad_rl.real_season import brought, elsewhere
from squad_rl.season_result import SeasonScore

CFG = SimpleNamespace(balls=120, matches=14)
WEAK = torch.zeros(1, 4, 4)
WEAK[0, 0, 0], WEAK[0, 1, 2] = -0.2, -0.1


def score(numbers, plays, backup):
    """One squad of len(numbers) players, whose value falls with their number."""
    n = len(numbers)
    pool = SimpleNamespace(value=torch.arange(n, 0, -1.0)[None], weak_kind=WEAK)
    squads = dict(index=torch.arange(n)[None, None], member=torch.ones(1, 1, n, dtype=torch.bool), plays=torch.tensor(plays)[None, None], backup=torch.tensor(backup)[None, None])
    return SeasonScore(pool, squads, CFG)(numbers).item() / CFG.matches


def test_too_many_balls_are_scaled_down():
    # 160 balls of batting at 0.1 and 0.3, scaled to 120; nobody bowls.
    assert score([[0.1, 80, 0, 0], [0.3, 80, 0, 0]], [True, True], [False, False]) == pytest.approx(60 * 0.1 + 60 * 0.3 - 0.1 * 120)


def test_backup_comes_before_the_rest_and_a_weak_player_last():
    # 50 from the 12, 40 from the backup, 20 from the other, 10 left to a weak batter.
    x = [[0.1, 50, 0, 0], [0.5, 20, 0, 0], [0.2, 40, 0, 0]]
    assert score(x, [True, False, False], [False, False, True]) == pytest.approx(50 * 0.1 + 40 * 0.2 + 20 * 0.5 + 10 * -0.2 - 0.1 * 120)


def test_an_empty_season_is_a_weak_team():
    assert score([[0.0, 0, 0, 0]], [True], [False]) == pytest.approx(120 * -0.2 + 120 * -0.1)


def test_missed_matches_and_players_nobody_signed():
    games = pd.DataFrame({"team": ["A", "A"], "match": [1, 2]})
    table = lambda rows: pd.DataFrame(rows, index=["played"], columns=[1, 2], dtype=float)
    season = {"bat": {"Balls": table([[30, 0]]), "Impact": table([[6, 0]])}, "bowl": {"Balls": table([[0, 24]]), "Impact": table([[0, 0]])}}
    other = pd.DataFrame({"Balls": [100.0, 10.0], "Impact": [50.0, 5.0]}, index=["unsold", "hardly played"])
    real = dict(season=season, matches=games, team=pd.Series({"played": "A"}), elsewhere={"bat": other, "bowl": other}, easier={"bat": 0.1, "bowl": 0.0})
    players = pd.DataFrame({"player": ["played", "unsold", "hardly played", "injured"], "status": ["sold", "unsold", "unsold", "sold"], "listed": 0, "bat_balls": 20.0, "bowl_balls": 0.0})
    none = brought(players, real, pd.Series(1.0, index=[1, 2]))
    assert none[:, 1].tolist() == [15, 0, 0, 0]                                    # 30 balls in one of his team's two matches
    full = elsewhere(players, real, none, WEAK[0].numpy())
    assert full[:, 1].tolist() == [15, 20, 20, 0]                                  # signed but absent brings nothing in either reading
    assert full[1:3, 0].tolist() == pytest.approx([0.5 - 0.2 - 0.1, -0.2])         # his rate elsewhere, or a weak player's
