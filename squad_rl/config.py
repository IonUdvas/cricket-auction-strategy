"""Every setting in one place. `load` reads a JSON file with any subset of them; an unknown name stops the run."""

import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass

TEAMS = 10


@dataclass
class Rules:
    max_squad: int = 25
    min_squad: int = 18
    max_overseas: int = 8
    # "bar": a team joins a fight only if its highest bid clears the bar. "any": any second bidder starts one.
    fight_rule: str = "bar"
    # Hard limits that keep our squad on the way to a complete one (actions.complete). False: only the penalty teaches it.
    keep_complete: bool = True


@dataclass
class Rivals:
    """How long rivals fight (mu) and how much they differ (sigma): g and d in the proposal. Drawn once per auction."""
    level: tuple = (0.4, 0.9)       # Phi(mu) is uniform in this range
    sigma: tuple = (0.5, 1.25)
    main_case: bool = False         # True: mu = 0 and sigma = 1, plain draws from the valuations


@dataclass
class Score:
    playing: int = 12               # 12 with the Impact Player rule, 11 without
    playing_overseas: int = 4
    min_bowl: int = 5
    min_bat: int = 6
    min_keeper: int = 1
    backup_weight: float = 0.5
    matches: int = 14
    balls: float = 120.0            # a team faces and bowls this many per match
    max_bowled: float = 24.0        # by one player


@dataclass
class Reward:
    kappa: float = 1.0              # weight of the rivals' strength; 0 only builds our own squad
    beta: float | None = None       # None: 1 / spread of team Impact in trial auctions (reward.calibrate)
    penalty: float | None = None    # M; None: penalty_factor times the largest |D| of the trial auctions
    penalty_factor: float = 6.0     # 2 left up to 7% of mega squads incomplete, 20 was unsteady (README)


@dataclass
class Learn:
    envs: int = 512
    steps: int = 128                # lots per auction between two updates
    updates: int = 120
    epochs: int = 4
    minibatches: int = 8
    lr: float = 1e-3
    gamma: float = 1.0              # an early lot matters as much as a late one
    lam: float = 0.995              # the reward comes after hundreds of lots: 0.95 and 0.98 learned much less, 1.0 was unsteady
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_choice: float = 0.01
    entropy_quantile: float = 0.002
    max_grad: float = 0.5
    target_kl: float = 0.03
    hidden: int = 256               # 128 is twice as fast and only a little weaker (README)
    critic_sees_limits: bool = True     # training only; the actor never sees them


@dataclass
class Config:
    rules: Rules = field(default_factory=Rules)
    rivals: Rivals = field(default_factory=Rivals)
    score: Score = field(default_factory=Score)
    reward: Reward = field(default_factory=Reward)
    learn: Learn = field(default_factory=Learn)


def _update(target, values, path=""):
    known = {f.name for f in fields(target)}
    for name, value in values.items():
        if name not in known:
            raise KeyError(f"unknown setting {path}{name}")
        now = getattr(target, name)
        if is_dataclass(now):
            _update(now, value, f"{path}{name}.")
        else:
            setattr(target, name, tuple(value) if isinstance(now, tuple) else value)
    return target


def make(values=None):
    cfg = _update(Config(), values or {})
    if cfg.rules.fight_rule not in ("bar", "any"):
        raise ValueError("rules.fight_rule is 'bar' or 'any'")
    return cfg


def load(path=None):
    if path is None:
        return make()
    with open(path) as f:
        return make(json.load(f))


def as_dict(cfg):
    return asdict(cfg)
