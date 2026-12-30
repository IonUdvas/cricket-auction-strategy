"""
Trainings, each in its own process:

    python -m src.auction_model_run <folder> <auction> <seed> [steps]

`folder` holds prep.pkl, the table of src/table.py, and may hold change.json with settings that
differ from configs/default.yaml: {"change": {"training": {...}}, "agent": {...}}. Only the
auctions before <auction> are trained on. The result is saved as <folder>/fits/<auction>_<seed>.pkl.

One training takes 8 to 9 minutes on one processor. The trainings do not depend on each other:
`run_all` runs as many side by side as there are processors.
"""

import copy
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from src import auction_model, settings


MODEL = ("job", "steps", "numbers", "first", "model", "scalers", "agent", "history", "minutes")      # what save_models keeps


def name_of(job):
    return "{}_{}".format(*job)


def fold(prepared, year):
    """(rows of the auctions before `year`, rows of `year`, encoders, role columns)."""
    before, last, encoders, roles = prepared
    every = pd.concat([before, last], ignore_index=True)
    out = []
    for rows in (every["auction_year"] < year, every["auction_year"] == year):
        f = every[rows].reset_index(drop=True)
        f.attrs = copy.deepcopy(before.attrs)
        if f.empty:
            raise ValueError(f"the table has no rows for {'the auctions before ' if not out else ''}{year}")
        out.append(f)
    return (*out, encoders, roles)


def settings_of(folder, steps=None):
    """The settings of the runs in `folder`."""
    path = Path(folder) / "change.json"
    given = json.loads(path.read_text()) if path.exists() else {}
    return settings.load(given.get("change"), given.get("agent"), steps)


def one(folder, year, seed, steps=None):
    torch.set_num_threads(1)
    folder, began = Path(folder), time.time()
    cfg = settings_of(folder, steps)
    result = auction_model.train(fold(pickle.loads((folder / "prep.pkl").read_bytes()), year), seed=seed, cfg=cfg)
    result.update(job=(year, seed), steps=cfg["training"]["budget_steps"], minutes=(time.time() - began) / 60)
    path = folder / "fits" / f"{name_of((year, seed))}.pkl"
    path.parent.mkdir(exist_ok=True)
    part = path.with_suffix(".part")            # a run that is stopped here must not leave half a file
    part.write_bytes(pickle.dumps(result))
    part.replace(path)


def save_models(fits, folder, cfg):
    """What a forecast needs of every training, without its forecast: one small file for each, and settings.json. For others to use."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for job, f in fits.items():
        (folder / f"{name_of(job)}.pkl").write_bytes(pickle.dumps({k: f[k] for k in MODEL}))
    first = next(iter(fits.values()))
    (folder / "settings.json").write_text(json.dumps({"steps": first["steps"], "settings": cfg}, indent=1))


def load_models(folder):
    """({(auction, seed): model}, their settings) of save_models."""
    folder = Path(folder)
    models = {tuple(f["job"]): f for f in (pickle.loads(p.read_bytes()) for p in sorted(folder.glob("*_*.pkl")))}
    return models, json.loads((folder / "settings.json").read_text())["settings"]


def forecast_with(models, prepared, cfg):
    """The saved models with their forecast (teams) worked out again from the table. Nothing is learned."""
    return {j: {**f, "teams": auction_model.forecast(f, fold(prepared, j[0]), j[1], cfg)} for j, f in models.items()}


def run_all(folder, jobs, steps=None, at_a_time=None):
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
                running[job] = subprocess.Popen([sys.executable, "-m", "src.auction_model_run", str(folder), *map(str, job), *([str(steps)] if steps else [])],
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
