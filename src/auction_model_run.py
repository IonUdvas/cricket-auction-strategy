"""
Train the model for one held-out auction, as its own process:

    python -m src.auction_model_run <folder> <auction> <seed> <steps>

`folder` holds prep.pkl (frames of every auction, prepare_holdout_data's
output), change.json (settings that differ from configs/default.yaml) and
purses.json. Only the auctions before the held-out one are trained on. The
result is saved as <folder>/fits/<auction>_<seed>.pkl.
"""
from __future__ import annotations

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path


def name_of(job):
    return "{}_{}".format(*job)


def fold(prep, year):
    """(rows of the auctions before `year`, rows of `year`, encoders, role columns)."""
    import pandas as pd
    before, last, encoders, roles = prep
    every = pd.concat([before, last], ignore_index=True)
    out = []
    for rows in (every["auction_year"] < year, every["auction_year"] == year):
        f = every[rows].reset_index(drop=True)
        f.attrs = copy.deepcopy(before.attrs)
        out.append(f)
    return (*out, encoders, roles)


def settings_for(change, steps, agent=None):
    """The whole configuration of one fit."""
    from src import training as T
    from src.experiments import _deep_update
    cfg = _deep_update(copy.deepcopy(T.config), copy.deepcopy(change))
    cfg["model"].update(shared_effect=True, state_formula=["gap", "overseas_used"])
    cfg["training"]["budget_steps"] = steps
    cfg["rl_double"] = {**(cfg.get("rl_double") or {}), **(agent or {})}
    return cfg


def one(folder, year, seed, steps):
    import torch
    torch.set_num_threads(1)
    from src import auction_model, training as T
    folder = Path(folder)
    prep = pickle.loads((folder / "prep.pkl").read_bytes())
    T.AUCTION_MAX_PURSES.update({int(k): v for k, v in json.loads((folder / "purses.json").read_text()).items()})
    given = json.loads((folder / "change.json").read_text())
    T.config.update(settings_for(given["change"], steps, given.get("agent")))
    began = time.time()
    result = auction_model.train(fold(prep, year), seed=seed, cfg=T.config)
    result.update(job=(year, seed), steps=steps, minutes=(time.time() - began) / 60)
    path = folder / "fits" / f"{name_of((year, seed))}.pkl"
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(result))
    part.replace(path)


def run_all(folder, jobs, steps, at_a_time=None):
    """Every (auction, seed) in its own process; what is finished already is not repeated."""
    folder = Path(folder)
    (folder / "fits").mkdir(exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    left = [j for j in jobs if not (folder / "fits" / f"{name_of(j)}.pkl").exists()]
    print(f"{len(jobs)} fits, {len(jobs) - len(left)} already there")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    running, failed, began, done = {}, [], time.time(), 0
    total = len(left)
    try:
        while left or running:
            while left and len(running) < (at_a_time or os.cpu_count() or 2):
                job = left.pop(0)
                log = open(folder / "logs" / f"{name_of(job)}.txt", "w")
                running[job] = subprocess.Popen([sys.executable, "-m", "src.auction_model_run", str(folder), *map(str, job), str(steps)],
                                                stdout=log, stderr=subprocess.STDOUT, env=env)
            time.sleep(1)
            for job in [j for j, p in running.items() if p.poll() is not None]:
                code, done = running.pop(job).returncode, done + 1
                if code:
                    failed.append(job)
                    print((folder / "logs" / f"{name_of(job)}.txt").read_text()[-1500:])
                spent = (time.time() - began) / 60
                print(f"{done}/{total}  {name_of(job)}  {'FAILED' if code else 'ok'}  {spent:.0f} min so far, about {spent / done * (total - done):.0f} left", flush=True)
    finally:
        for p in running.values():
            p.terminate()
    if failed:
        raise RuntimeError(f"these fits failed (see {folder / 'logs'}): {[name_of(j) for j in failed]}")


if __name__ == "__main__":
    folder_, *numbers_ = sys.argv[1:]
    one(folder_, *map(int, numbers_))
