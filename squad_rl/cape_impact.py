"""
Impact per ball and expected balls of real players, from CAPE, for one auction at a time.

    python -m squad_rl.cape_impact --snapshots <folder> --balls <slim.parquet> --engine <cape-engine-code> \
        --lists <completed_players folder> --archetypes <player_archetypes.csv> --out <folder>

`--snapshots` holds one CAPE fit per auction, <year>.parquet, each fitted only on matches before that auction's date.
Every number for auction A comes from snapshot A, and every constant learned for A comes from seasons that were over by then.
The ball-by-ball data are private: nothing this writes belongs in the repository.

A player's numbers are his own, pulled towards the average for his job:

    Impact per ball   (Impact + n0 * average) / (balls + n0)                     all T20 before the auction
    balls per match   (m * own + m0 * average) / (m + m0),  m his matches        the two years before the auction

The Impact per ball is then counted from the average IPL ball, as every team faces and bowls the same 120 balls. The
averages are those of IPL matches in the last three seasons before the auction, per listed role for Impact and per usual
batting position or bowling job for balls. n0 and m0 are the values that best predicted the IPL seasons before the auction.
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CUTOFF = {2018: "2018-01-27", 2019: "2018-12-18", 2020: "2019-12-19", 2021: "2021-02-18", 2022: "2022-02-12", 2023: "2022-12-23",
          2024: "2023-12-19", 2025: "2024-11-24", 2026: "2025-12-16", 2027: "2026-12-16"}
IPL = "Indian Premier League"
LISTED = {"Batter": 0, "Bowler": 1, "Allrounder": 2, "WK-Batter": 3}
PLACES = ("opener", "3 to 4", "5 to 7", "8 to 11")      # usual batting position
JOBS = ("pace, new ball", "pace, middle", "pace, death", "spin")

# One person under two names in the ball-by-ball data: every name on the left is counted with the one on the right.
SPELLINGS = {
    "CV Varun": "Varun Chakravarthy", "Varun Chakaravarthy": "Varun Chakravarthy", "Wanindu Hasaranga de Silva": "Wanindu Hasaranga",
    "Philip Salt": "Phil Salt", "Shahrukh Khan": "M Shahrukh Khan", "B Sai Sudharsan": "Sai Sudharsan", "Ravisrinivasan Sai Kishore": "Sai Kishore",
    "P Simran Singh": "Prabhsimran Singh", "M Prasidh Krishna": "Prasidh Krishna", "Joshua Little": "Josh Little", "Daniel Christian": "Dan Christian",
    "MD Choudhary": "Mukesh Choudhary", "Aman Khan": "Aman Hakim Khan", "SR Dubey": "Saurabh Dubey", "William ORourke": "Will O’Rourke",
    "SS Mishra": "Sushant Mishra", "MJ Suthar": "Manav Suthar", "Smaran Ravichandran": "R Smaran", "Sharath BR": "BR Sharath",
    "Raj Angad Bawa": "Raj Bawa", "Digvesh Singh": "Digvesh Rathi", "Akash Maharaj Singh": "Akash Singh",
    "JDS Neesham": "James Neesham", "Jimmy Neesham": "James Neesham", "Donavon Ferreira": "Donovan Ferreira", "R Vinay Kumar": "Vinay Kumar",
    "S Sandeep Warrier": "Sandeep Warrier", "A Ashish Reddy": "Ashish Reddy", "KB Arun Karthik": "Arun Karthik", "Jalaj S Saxena": "Jalaj Saxena",
    "R Sanjay Yadav": "Sanjay Yadav", "S Sreesanth": "Sreesanth", "Y Prithvi Raj": "Prithvi Raj", "Will O'Rourke": "Will O’Rourke",
}

# Names on the auction lists that the table of roles does not lead to the right record.
LISTED_AS = {"Karan Sharma": "Karan Sharma", "Shivam Singh": "Shivam Singh", "Ajay Jadav Mandal": "Ajay Mandal", "Divyansh joshi": "Divyansh Joshi",
             "Chinntla Rakshann Readdi": "Rakshan Readdi", "Maramreddy Hemanth Reddy": "M Hemanth Reddy", "G Ajitesh": "Guruswamy Ajitesh",
             "Ajitesh Guruswamy": "Guruswamy Ajitesh"}


def one_name(names):
    unique = pd.Series(names.unique())
    clean = unique.str.replace("\xa0", " ").str.replace(r"\s+", " ", regex=True).str.strip()
    return names.map(dict(zip(unique, clean.replace(SPELLINGS))))


def per_match(balls, table):
    """One row per player and match: balls faced and bowled, their Impact, batting place and bowling job."""
    d = balls.loc[table.index, ["match_uid", "innings", "over", "ball", "match_date", "competition", "batsman", "bowler", "phase", "bowler_type_grp"]]
    d = d.assign(batsman=one_name(d["batsman"].astype(str)), bowler=one_name(d["bowler"].astype(str)), legal=table["legal"].to_numpy(float), at=np.arange(len(d)))
    key = ["match_uid", "innings"]
    first = d.groupby([*key, "batsman"], sort=False)["at"].min().reset_index()
    first["position"] = first.groupby(key)["at"].rank().astype(int)
    first["place"] = np.digitize(first["position"], [3, 5, 8])
    bat = d.groupby([*key, "batsman"], sort=False)["legal"].sum().rename("faced").reset_index().merge(first[[*key, "batsman", "place"]], on=[*key, "batsman"])
    style = d["bowler_type_grp"].astype(str)
    d["spin"] = style.str.contains("spin").astype(float).where(~style.isin(["Unknown", "Other"]))
    phase = pd.factorize(d["phase"].astype(str), sort=True)
    d["phase_n"], d.attrs["phases"] = phase[0], list(phase[1])
    bowl = d.groupby([*key, "bowler"], sort=False).agg(bowled=("legal", "sum"), spin=("spin", "mean")).reset_index()
    for i, n in enumerate(phase[1]):
        bowl[f"in {n}"] = d[d["phase_n"] == i].groupby([*key, "bowler"])["legal"].sum().reindex(pd.MultiIndex.from_frame(bowl[[*key, "bowler"]])).fillna(0).to_numpy()
    when = d.drop_duplicates("match_uid").set_index("match_uid")[["match_date", "competition"]]
    add = lambda x, who: x.rename(columns={who: "player"}).join(when, on="match_uid")
    return add(bat, "batsman"), add(bowl, "bowler"), list(phase[1])


class Snapshot:
    """What was known before one auction."""

    def __init__(self, year, folder, balls, cape, spinners=()):
        self.year, self.date, self.spinners = year, pd.Timestamp(CUTOFF[year]), set(spinners)
        table = pd.read_parquet(Path(folder) / f"{year}.parquet")
        if (balls.loc[table.index, "match_date"] >= self.date).any():
            raise ValueError(f"snapshot {year} holds matches on or after {CUTOFF[year]}")
        self.bat, self.bowl, self.phases = per_match(balls, table)
        when, ipl = balls.loc[table.index, "match_date"], balls.loc[table.index, "competition"] == IPL
        rows = {"all": None, "ipl3": table.index[ipl & (when.dt.year >= when[ipl].dt.year.max() - 2)], "season": table.index[ipl & (when.dt.year == year - 1)]}
        self.value = {(role, n): self._sum(f(balls, table, rows=r)) for n, r in rows.items() if r is None or len(r)
                      for role, f in (("bat", cape.batting_values), ("bowl", cape.bowling_values))}

    @staticmethod
    def _sum(x):
        x = x[["Balls", "Impact"]].copy()
        x.index = one_name(pd.Series(x.index.astype(str))).to_numpy()
        return x.groupby(level=0).sum()

    def recent(self, which, years=2, ipl=False, seasons=None):
        d = getattr(self, which)
        keep = d["match_date"] >= self.date - pd.DateOffset(years=years) if seasons is None else d["match_date"].dt.year.isin(seasons)
        return d[keep & ((d["competition"] == IPL) | (not ipl))]

    def jobs(self, years=2):
        """Usual batting place, and bowling job, of everyone who played in the last years. Then balls per match."""
        b, w = self.recent("bat", years), self.recent("bowl", years)
        played = pd.concat([b[["player", "match_uid"]], w[["player", "match_uid"]]]).drop_duplicates().groupby("player").size()
        place = b.groupby(["player", "place"]).size().unstack(fill_value=0).reindex(columns=range(4), fill_value=0).idxmax(axis=1)
        g = w.groupby("player")[[f"in {p}" for p in self.phases] + ["bowled"]].sum()
        job = self.job_of(w)
        out = pd.DataFrame({"matches": played}).join(place.rename("place")).join(job.rename("job"))
        out["faced"] = b.groupby("player")["faced"].sum().reindex(out.index).fillna(0) / out["matches"]
        out["bowled"] = g["bowled"].reindex(out.index).fillna(0) / out["matches"]
        return out

    def job_of(self, w):
        g = w.groupby("player")[[f"in {p}" for p in self.phases]].sum()
        spin = w.groupby("player")["spin"].mean()
        spin = spin.fillna(pd.Series(spin.index.isin(self.spinners), index=spin.index).astype(float)) > 0.5
        name = {p: ("death" if "death" in p.lower() else "new" if "power" in p.lower() else "middle") for p in self.phases}
        part = g.div(g.sum(axis=1).clip(lower=1), axis=0).rename(columns={f"in {p}": name[p] for p in self.phases})
        over = {"new": 6, "middle": 9 if part.shape[1] == 3 else 14, "death": 5}           # overs of each phase: who bowls more than his share there
        most = part.div(pd.Series({c: over[c] for c in part})).idxmax(axis=1).map({"new": 0, "middle": 1, "death": 2})
        return most.where(~spin, 3)


def averages(s, listed):
    """IPL averages of the last three seasons: Impact per ball by listed role, balls per match by place and job (a player's usual one)."""
    rate, level = {}, {}
    for role in ("bat", "bowl"):
        v = s.value[role, "ipl3"].join(listed.rename("listed"), how="inner")
        everyone = s.value[role, "ipl3"].sum()
        level[role] = everyone["Impact"] / everyone["Balls"]
        g = v.groupby("listed")[["Balls", "Impact"]].sum()
        rate[role] = (g["Impact"] / g["Balls"].clip(lower=1)).where(g["Balls"] >= 300).reindex(range(4))
        rate[role] = rate[role].fillna(rate[role].min())                                   # hardly anyone of this role bowls: as the worst
    last = s.recent("bat", 50, ipl=True)["match_date"].dt.year.max()
    b, w, j = s.recent("bat", ipl=True, seasons=range(last - 2, last + 1)), s.recent("bowl", ipl=True, seasons=range(last - 2, last + 1)), s.jobs(3)
    n = pd.concat([b[["player", "match_uid"]], w[["player", "match_uid"]]]).drop_duplicates().groupby("player").size().rename("n")
    x = pd.DataFrame(n).join(b.groupby("player")["faced"].sum()).join(w.groupby("player")["bowled"].sum()).fillna(0).join(j[["place", "job"]]).join(listed.rename("listed"))
    mean = lambda by, what: (lambda g: g[what] / g["n"])(x.groupby(by)[[what, "n"]].sum())
    return dict(level=level, bat=rate["bat"], bowl=rate["bowl"], faced=mean("place", "faced").reindex(range(4)), faced_role=mean("listed", "faced").reindex(range(4)),
                bowled=mean(["listed", "job"], "bowled"), bowled_role=mean("listed", "bowled").reindex(range(4)))


def expect(s, players, avg, n0):
    """players: a table with `player` (name in the balls, or missing) and `listed`. Adds the four numbers and how much record there is."""
    out, jobs = players.copy(), s.jobs()
    j = jobs.reindex(out["player"])
    listed = out["listed"].to_numpy()
    for role in ("bat", "bowl"):
        v = s.value[role, "all"].reindex(out["player"]).fillna(0)
        a = avg[role].to_numpy()[listed]
        out[f"{role}_rate"] = (v["Impact"].to_numpy() + n0[role] * a) / (v["Balls"].to_numpy() + n0[role]) - avg["level"][role]
        out[f"{role}_record"] = v["Balls"].to_numpy()
    m = j["matches"].fillna(0).to_numpy()
    at = j["place"].to_numpy(float)
    usual = np.where(np.isnan(at), avg["faced_role"].to_numpy()[listed], avg["faced"].to_numpy()[np.nan_to_num(at).astype(int)])
    out["bat_balls"] = (m * j["faced"].fillna(0).to_numpy() + n0["faced"] * usual) / (m + n0["faced"])
    with_job = pd.MultiIndex.from_arrays([listed, j["job"].to_numpy()])
    usual = avg["bowled"].reindex(with_job).to_numpy()
    usual = np.where(np.isnan(usual), avg["bowled_role"].fillna(0).to_numpy()[listed], usual)
    own = j["bowled"].fillna(0).to_numpy()
    bowls = np.isin(listed, (1, 2)) | (own > 1)                                            # a batter who never bowls is not expected to
    out["bowl_balls"] = np.where(bowls, (m * own + n0["bowled"] * usual) / (m + n0["bowled"]), 0.0).clip(0, 24)
    out["matches"], out["place"], out["job"] = m, at, j["job"].to_numpy(float)
    return out


GRID = {"bat": (100, 200, 400, 800, 1600, 3200, 6400), "bowl": (200, 400, 800, 1200, 1600, 2400, 4800), "faced": (2, 4, 8, 15, 25, 40), "bowled": (2, 4, 8, 15, 25, 40)}


def learn(year, snapshots, lists):
    """n0 and m0 with the smallest error on the IPL seasons between the auctions before this one."""
    miss = {k: np.zeros(len(g)) for k, g in GRID.items()}
    for before in range(2018, year):
        s, after = snapshots[before], snapshots[before + 1]
        listed = lists[before].dropna(subset=["player"]).drop_duplicates("player")
        avg = averages(s, listed.set_index("player")["listed"])
        b, w = (x[(x["competition"] == IPL) & (x["match_date"].dt.year == before)] for x in (after.bat, after.bowl))
        n = pd.concat([b[["player", "match_uid"]], w[["player", "match_uid"]]]).drop_duplicates().groupby("player").size()
        for i in range(max(map(len, GRID.values()))):
            e = expect(s, listed, avg, {k: g[min(i, len(g) - 1)] for k, g in GRID.items()}).set_index("player")
            for role in ("bat", "bowl"):
                if i < len(GRID[role]):
                    t = after.value[role, "season"].join(e[f"{role}_rate"], how="inner")
                    t = t[t["Balls"] > 0]
                    real, w_ = t["Impact"] / t["Balls"], t["Balls"]
                    gap = real - t[f"{role}_rate"]
                    gap = gap - np.average(gap, weights=w_)                                 # the level of a season is not his doing
                    miss[role][i] += (w_ * gap ** 2).sum()
            for what, d, col in (("faced", b, "bat_balls"), ("bowled", w, "bowl_balls")):
                if i < len(GRID[what]):
                    t = e[[col]].join(n.rename("n"), how="inner")
                    real = d.groupby("player")[what].sum().reindex(t.index).fillna(0) / t["n"]
                    miss[what][i] += (t["n"] * (real - t[col]) ** 2).sum()
    return {k: GRID[k][int(v.argmin())] for k, v in miss.items()}


def read_lists(folder, archetypes, known):
    """{year: playerId, playerName, team, status, listed, overseas, player}: the lists of each auction, with the names used in the balls."""
    a = pd.read_csv(archetypes).drop_duplicates("player_id").set_index("player_id")
    alias = dict(pd.read_csv(Path(importlib.import_module("cape").__file__).parent / "data" / "aliases_men.csv").iloc[:, :2].itertuples(index=False))
    # These listed players share a name with somebody else in the balls.
    not_him = {"Lalit M Yadav", "Avinash Singh"}

    def find(pid, name):
        if name in not_him:
            return None
        if LISTED_AS.get(name) in known:
            return LISTED_AS[name]
        recorded = a["bbb_player"].get(pid)
        for n in (recorded, name):
            if isinstance(n, str):
                for z in (alias.get(n, n), n):
                    z = SPELLINGS.get(z, z)
                    if z in known:
                        return z
        return None

    out = {}
    for f in sorted(Path(folder).glob("completed_players_*.csv")):
        d = pd.read_csv(f)
        listed = d["role"].str.replace("Batsman", "Batter").str.replace(r".*Allrounder", "Allrounder", regex=True).map(LISTED)
        if listed.isna().any():
            raise ValueError(f"{f.name}: unknown role {d['role'][listed.isna()].unique()}")
        out[int(f.stem[-4:])] = pd.DataFrame({"playerId": d["playerId"], "playerName": d["playerName"], "team": d["playsForTeam"], "status": d["auctionStatus"],
                                             "listed": listed.astype(int), "overseas": d["isPlayerOverseas"].astype(bool), "player": [find(i, n) for i, n in zip(d["playerId"], d["playerName"])]})
    style = a["finger_spin"].fillna(False).astype(bool) | a["wrist_spin"].fillna(False).astype(bool)
    return out, style


def backup_roles(x, style):
    """(N, 6) the jobs of scenario.ROLES a player can back up, from his listed role and where he usually bats."""
    k, low = x["listed"].to_numpy(), x["place"].fillna(1).to_numpy() >= 2
    spin = np.where(np.isnan(x["job"]), x["playerId"].map(style).fillna(False), x["job"] == 3).astype(bool)
    bats, bowls = k != 1, (k == 1) | (k == 2)
    return np.stack([k == 3, bats & ~low, bats & low, k == 2, bowls & ~spin, bowls & spin], 1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n in ("snapshots", "balls", "engine", "lists", "archetypes", "out"):
        a.add_argument(f"--{n}", required=True)
    a.add_argument("--auctions", type=int, nargs="+", default=[2022, 2023, 2024, 2025, 2026, 2027])
    a = a.parse_args()
    sys.path.insert(0, a.engine)
    cape = importlib.import_module("cape")
    balls = pd.read_parquet(a.balls)
    balls["match_date"] = pd.to_datetime(balls["match_date"])
    known = set(one_name(pd.concat([balls["batsman"], balls["bowler"]]).astype(str).drop_duplicates()))
    lists, style = read_lists(a.lists, a.archetypes, known)
    spinners = {p for x in lists.values() for p, i in zip(x["player"], x["playerId"]) if p and style.get(i, False)}
    snapshots = {y: Snapshot(y, a.snapshots, balls, cape, spinners) for y in range(2018, max(a.auctions) + 1)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for y in a.auctions:
        s, n0 = snapshots[y], learn(y, snapshots, lists)
        listed = lists[y].dropna(subset=["player"]).drop_duplicates("player").set_index("player")["listed"]
        before = pd.concat([lists[z] for z in range(y - 3, y) if z in lists]).dropna(subset=["player"]).drop_duplicates("player", keep="last").set_index("player")["listed"]
        x = expect(s, lists[y], averages(s, pd.concat([listed, before[~before.index.isin(listed.index)]])), n0)
        roles = backup_roles(x, style)
        for i, n in enumerate(("keeper", "top order", "finisher", "all-rounder", "pace", "spin")):
            x[f"backup {n}"] = roles[:, i]
        x["v"] = 14 * (x["bat_rate"] * x["bat_balls"] + x["bowl_rate"] * x["bowl_balls"])
        x.to_csv(Path(a.out) / f"impact_{y}.csv", index=False)
        print(y, n0, f"{len(x)} players, {int(x['player'].isna().sum())} without a record by name, {int((x['matches'] < 1).sum())} without a match in two years", flush=True)


if __name__ == "__main__":
    main()
