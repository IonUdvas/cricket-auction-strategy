"""The settings of a run: configs/default.yaml with the changes of the run."""

import copy
import os

import yaml

DEFAULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "default.yaml")


def load(change=None, agent=None, steps=None):
    """
    The settings as nested dicts. change: {"model": {...}, "training": {...}, "data": {...}},
    agent: settings of the bidding agent, steps: length of the training.
    """
    with open(DEFAULTS) as f:
        cfg = yaml.safe_load(f)
    for block, given in {**(change or {}), "agent": {**(change or {}).get("agent", {}), **(agent or {})}}.items():
        for name, value in given.items():
            if name not in cfg.get(block, {}):
                raise ValueError(f"unknown setting {block}.{name}")
            cfg[block][name] = copy.deepcopy(value)
    if steps is not None:
        cfg["training"]["budget_steps"] = int(steps)
    return cfg
