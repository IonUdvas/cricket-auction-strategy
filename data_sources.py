"""
Where the data is. The repository holds code only.

Two Kaggle datasets are needed:

    udvasbasak2/ipl-auction-model-inputs   Cricsheet matches, player tables, the update for 2027
    udvasbasak2/ipl-auction-trail-data     rosters, bids and earnings of every auction

Files are found by name, because the folder a dataset is mounted under depends on how it was
attached. /kaggle/working comes first, so tables built in this session win. Away from Kaggle, set
CRICKET_DATA_DIR to one folder or several separated by ":". The repository itself is never
searched: a copy lying in the clone would be used without anyone noticing.
"""

import glob
import os

KAGGLE_INPUT, KAGGLE_WORKING = "/kaggle/input", "/kaggle/working"
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
MAX_DEPTH = 6
SKIP = {".git", "__pycache__", ".ipynb_checkpoints"}

# The newest auction. Its files carry the year in their name and replace the older ones.
UPDATE = 2027

FILES = {   # key: file name. "{year}" in a path is left for the caller to fill in.
    "archetypes": f"player_archetypes_{UPDATE}.csv",
    "resolution": f"cricinfo_resolution_{UPDATE}.csv",
    "overrides": f"identity_overrides_{UPDATE}.csv",
    "debuts": f"cricbuzz_debuts_{UPDATE}.csv",
    "bid_increments": f"bid_increments_{UPDATE}.csv",
    "mocks": f"mock_prices_{UPDATE}.csv",
}
AUCTION_FILES = {"players": "completed_players", "bids": "auction_trail", "earnings": "earnings"}


class DataNotFound(FileNotFoundError):
    pass


def _inside(path, folder):
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    return path == folder or path.startswith(folder + os.sep)


def _inside_repo(path):
    return _inside(path, REPO_ROOT)


def data_roots():
    """The folders that are searched, in order."""
    roots = [p for p in os.environ.get("CRICKET_DATA_DIR", "").split(os.pathsep) if p] + [KAGGLE_WORKING]
    roots += sorted(glob.glob(os.path.join(KAGGLE_INPUT, "datasets", "*", "*"))) + sorted(glob.glob(os.path.join(KAGGLE_INPUT, "*")))
    out = []
    for r in map(os.path.abspath, roots):
        if os.path.isdir(r) and r not in out and not _inside_repo(r) and r != os.path.join(KAGGLE_INPUT, "datasets"):
            out.append(r)
    return out


def _walk(root):
    depth = root.rstrip(os.sep).count(os.sep)
    for folder, folders, files in os.walk(root, followlinks=True):
        folders[:] = sorted(d for d in folders if d not in SKIP and not _inside_repo(os.path.join(folder, d)))
        if folder.rstrip(os.sep).count(os.sep) - depth >= MAX_DEPTH:
            folders[:] = []
        yield folder, folders, files


def _missing(what):
    return DataNotFound(
        f"could not find {what} in\n  " + "\n  ".join(data_roots() or ["(nothing is mounted)"])
        + "\nAttach the Kaggle datasets udvasbasak2/ipl-auction-model-inputs and udvasbasak2/ipl-auction-trail-data "
          "in their latest version, or set CRICKET_DATA_DIR.")


def find_file(*names, required=True):
    """The first file found under one of `names`; an earlier name wins over an earlier folder."""
    for name in names:
        for root in data_roots():
            for folder, _, files in _walk(root):
                if name in files:
                    return os.path.join(folder, name)
    if required:
        raise _missing(" or ".join(names))
    return None


def find_dir(name, contains, required=True):
    """A folder called `name` that holds the file `contains`, so that an empty one does not count."""
    for root in data_roots():
        for folder, _, files in _walk(root):
            if os.path.basename(folder) == name and contains in files:
                return folder
    if required:
        raise _missing(f"a folder {name} with {contains}")
    return None


def auction_template(kind):
    """The path of the rosters ("players"), "bids" or "earnings" with {year} in place of the season."""
    name = AUCTION_FILES[kind]
    return os.path.join(find_dir(name, f"{name}_{UPDATE}.csv"), name + "_{year}.csv")


def bbb_dir(required=True):
    """The ball-by-ball tables, built by kaggle_session.prepare()."""
    return find_dir("bbb", "deliveries.parquet", required)


def home_fit_dir(required=True):
    """How players do at grounds like each team's home, built by pipelines/build_home_fit.py."""
    return find_dir("venue_impact_cricsheet", "player_venue_impact.parquet", required)


def locate(built=True):
    """
    Every file that the table of auctions (src/table.py) and the notebooks read. built=False leaves out
    those that kaggle_session.prepare() can build.
    """
    out = {key: find_file(name) for key, name in FILES.items() if built or key != "bid_increments"}
    out.update({kind: auction_template(kind) for kind in AUCTION_FILES})
    if built:
        out["venue"], out["bbb_dir"] = home_fit_dir(), bbb_dir()
    return out


def cricsheet_sources():
    """The Cricsheet archives (*_json.zip) or, where Kaggle unpacked them, the folders of match files."""
    archives, folders = [], []
    for root in data_roots():
        if _inside(root, KAGGLE_WORKING):
            continue
        for folder, _, files in _walk(root):
            archives += [os.path.join(folder, f) for f in files if f.endswith("_json.zip")]
            if folder.endswith("_json") and any(f.endswith(".json") for f in files):
                folders.append(folder)
    if not archives + folders:
        raise _missing("the Cricsheet matches")
    return sorted(set(archives), key=os.path.basename) + sorted(set(folders))


def output_dir(subdir=""):
    """Where this session may write: /kaggle/working, or CRICKET_OUTPUT_DIR (./outputs) away from Kaggle."""
    base = KAGGLE_WORKING if os.path.isdir(KAGGLE_WORKING) else os.path.abspath(os.environ.get("CRICKET_OUTPUT_DIR", "outputs"))
    path = os.path.join(base, subdir)
    if _inside_repo(path):
        raise ValueError(f"data must not be written into the repository ({path}): set CRICKET_OUTPUT_DIR")
    os.makedirs(path, exist_ok=True)
    return path
