"""The settings of a run: configs/default.yaml with the changes of the run."""

import copy
import os

import yaml

DEFAULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "default.yaml")

# Names that saved runs carry and that are no settings any more. The code always does what the
# value here says; a run saved with another value cannot be repeated and is refused.
FIXED = {
    "training": {"column_lasso": 0.0, "sample_weighting": "type", "type_weights": {"left": 1.0, "interval": 1.0, "right": 1.0}},
    "data": {"career_stats": "shrunk", "edition_context": False, "rival_money_features": False,
             "price_normalisation": "purse", "scarcity_index": True},
}


def load(change=None, agent=None, steps=None):
    """
    The settings as nested dicts. change: {"model": {...}, "training": {...}, "data": {...}},
    agent: settings of the bidding agent, steps: length of the training.
    """
    with open(DEFAULTS) as f:
        cfg = yaml.safe_load(f)
    for block, given in {**(change or {}), "agent": {**(change or {}).get("agent", {}), **(agent or {})}}.items():
        for name, value in given.items():
            if name in FIXED.get(block, {}):
                if value != FIXED[block][name]:
                    raise ValueError(f"{block}.{name} is {value!r}, but the code only knows {FIXED[block][name]!r}")
            elif name not in cfg.get(block, {}):
                raise ValueError(f"unknown setting {block}.{name}")
            else:
                cfg[block][name] = copy.deepcopy(value)
    if steps is not None:
        cfg["training"]["budget_steps"] = int(steps)
    return cfg
