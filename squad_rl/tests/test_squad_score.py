"""The best 12 and the backups against trying everything."""

from itertools import combinations, permutations

import torch

from squad_rl.config import Score
from squad_rl.squad_score import SquadScore

WEAK_KIND = torch.tensor([[[-0.1, 15, 0, 0], [0, 2, -0.1, 20], [-0.1, 8, -0.1, 12], [-0.1, 15, 0, 0]]])
WEAK_ROLE = torch.full((1, 6), -20.0)


def squad(M, seed, abroad=0.4):
    g = torch.Generator().manual_seed(seed)
    kind = torch.multinomial(torch.tensor([0.25, 0.35, 0.25, 0.15]), M, replacement=True, generator=g)
    z = torch.randn(M, generator=g)
    bat, bowl = torch.tensor([16.0, 2, 9, 15])[kind], torch.tensor([0.0, 20, 13, 0])[kind]
    return dict(value=14 * (0.1 * z * bat + 0.08 * z * bowl), kind=kind, overseas=torch.rand(M, generator=g) < abroad, member=torch.ones(M, dtype=torch.bool),
                bat_rate=0.1 * z, bat_balls=bat, bowl_rate=0.08 * z, bowl_balls=bowl, roles=torch.rand(M, 6, generator=g) < 0.35)


def one(q):
    return {k: v[None] for k, v in q.items()}


def allowed(q, x, cfg):
    k = q["kind"][list(x)]
    return ((k == 3).sum() >= 1 and ((k == 1) | (k == 2)).sum() >= cfg.min_bowl and (k != 1).sum() >= cfg.min_bat
            and q["overseas"][list(x)].sum() <= cfg.playing_overseas)


def test_best_twelve_is_the_best_of_all():
    compared = 0
    for playing in (11, 12):
        cfg = Score(playing=playing)
        score = SquadScore(cfg)
        for seed in range(6):
            q = squad(15, seed)
            by_hand = [float(q["value"][list(x)].sum()) for x in combinations(range(15), playing) if allowed(q, x, cfg)]
            out = score(one(q), WEAK_KIND, WEAK_ROLE)
            if not by_hand:
                assert out["fillers"] > 0
                continue
            x = out["plays"][0].nonzero()[:, 0].tolist()
            assert len(x) == playing and out["fillers"] == 0 and allowed(q, x, cfg)
            assert abs(float(q["value"][x].sum()) - max(by_hand)) < 0.02
            compared += 1
    assert compared >= 6


def test_backups_are_the_best_assignment():
    score = SquadScore(Score())
    for seed in range(8):
        q = one(squad(7, 100 + seed))
        total, used = score._backups(q["value"], q["roles"], q["member"], WEAK_ROLE)
        v, can, best = q["value"][0], q["roles"][0], -1e9
        for p in permutations(list(range(7)) + [None] * 2, 6) if seed < 2 else []:
            best = max(best, sum(float(v[k]) if k is not None and can[k, r] and v[k] > -20 else -20.0 for r, k in enumerate(p)))
        if seed < 2:
            assert abs(float(total) - best) < 0.01
        gains = (v[used[0]] + 20).sum() - 120
        assert abs(float(total) - float(gains)) < 0.01


def test_balls_add_up():
    """Five equal bowlers and seven equal batters: 120 balls each way, whatever their own averages are."""
    kind = torch.tensor([3] + [0] * 6 + [1] * 5)
    bat, bowl = torch.where(kind == 1, 0.0, 30.0), torch.where(kind == 1, 10.0, 0.0)
    q = dict(value=14 * (0.1 * bat + 0.05 * bowl), kind=kind, overseas=torch.zeros(12, dtype=torch.bool), member=torch.ones(12, dtype=torch.bool),
             bat_rate=torch.full((12,), 0.1), bat_balls=bat, bowl_rate=torch.full((12,), 0.05), bowl_balls=bowl, roles=torch.zeros(12, 6, dtype=torch.bool))
    out = SquadScore(Score(backup_weight=0.0))(one(q), WEAK_KIND, WEAK_ROLE)
    assert torch.isclose(out["impact"], torch.tensor([14 * (120 * 0.1 + 120 * 0.05)]), atol=0.01)


def test_empty_places_are_counted():
    q = one(squad(12, 3))
    q["member"] = torch.zeros(1, 12, dtype=torch.bool)
    assert SquadScore(Score())(q, WEAK_KIND, WEAK_ROLE)["fillers"] == 12


def test_piling_up_one_role_does_not_add_depth():
    """Three spare players for one role: only the best counts."""
    score = SquadScore(Score())
    roles = torch.zeros(1, 3, 6, dtype=torch.bool)
    roles[:, :, 1] = True
    total, used = score._backups(torch.tensor([[10.0, 30.0, 20.0]]), roles, torch.ones(1, 3, dtype=torch.bool), WEAK_ROLE)
    assert float(total) == 30 - 5 * 20 and used.tolist() == [[False, True, False]]
