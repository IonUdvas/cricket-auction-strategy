"""
From a fresh session to the paths of every input file:

    from kaggle_session import prepare
    files = prepare()

The ball-by-ball tables are built from the Cricsheet matches the first time (about five minutes)
and used again after that. They are not kept in a dataset, where they could fall behind the
matches without anyone noticing.
"""

import os
import subprocess
import sys
import time

import data_sources as ds

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))


def _run(module):
    start = time.time()
    print(f"python -m {module}", flush=True)
    subprocess.run([sys.executable, "-m", module], cwd=REPO_ROOT, check=True)
    print(f"  done in {time.time() - start:.0f} s", flush=True)


def prepare():
    """Builds what is missing and returns {name: path} (data_sources.locate)."""
    files = ds.locate(ball_tables=False)        # first, so that a missing dataset stops here and not after the build
    if not ds.bbb_dir(required=False):
        _run("pipelines.build_bbb")
    if not os.path.exists(os.path.join(ds.bbb_dir(), "player_crosswalk.parquet")):
        _run("pipelines.build_player_names")
    files["bbb_dir"] = ds.bbb_dir()
    for name, path in files.items():
        print(f"{name:15s} {path}")
    return files


if __name__ == "__main__":
    prepare()
