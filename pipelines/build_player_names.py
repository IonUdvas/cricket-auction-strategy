"""
The everyday names of the players: player_crosswalk.parquet, next to the ball-by-ball tables.

Cricsheet files Harshal Patel as "HV Patel", which leaves only initials to match an auction name
with, and there are other H Patels. A second ball-by-ball feed has the everyday names under the
players' Cricinfo ids, which Cricsheet's register also carries.

    python -m pipelines.build_player_names

That feed is private. A dataset can hold NAMES in its place: the columns of `everyday_names` for the
players of the auctions and the namesakes they could be mistaken for (839 people), which gives the
same matches.
"""

import os

import pandas as pd

import data_sources as ds

FEEDS = ("t20_bbb-updated", "t20_bbb")      # the newer one, and the older one, which has matches the newer dropped
NAMES = f"player_names_{ds.UPDATE}.csv"


def _read(name):
    path = ds.find_file(f"{name}.parquet", f"{name}.csv")
    columns = ["p_bat", "bat", "p_bowl", "bowl"]
    d = pd.read_parquet(path, columns=columns) if path.endswith(".parquet") else pd.read_csv(path, usecols=columns)
    return pd.concat([d[[i, n]].drop_duplicates().set_axis(["cricinfo_id", "display_name"], axis=1)
                      for i, n in (("p_bat", "bat"), ("p_bowl", "bowl"))])


def everyday_names():
    """One row per Cricinfo id: cricinfo_id, display_name."""
    ready = ds.find_file(NAMES, required=False)
    if ready:
        return pd.read_csv(ready, keep_default_na=False)
    names = pd.concat([_read(f) for f in FEEDS]).dropna()
    names["cricinfo_id"] = names["cricinfo_id"].astype("int64")
    return names.sort_values("display_name").drop_duplicates("cricinfo_id")


def build(people):
    """One row per person: person_id, display_name, cricinfo_id. people: people.parquet as a frame."""
    names = everyday_names()
    ids = people.dropna(subset=["key_cricinfo"]).astype({"key_cricinfo": "int64"})
    ids = ids[~ids["key_cricinfo"].duplicated(keep=False)]      # an id given to two people says who neither is
    return ids[["person_id", "key_cricinfo"]].rename(columns={"key_cricinfo": "cricinfo_id"}).merge(names, on="cricinfo_id")


def main():
    folder = ds.bbb_dir()
    out = build(pd.read_parquet(os.path.join(folder, "people.parquet")))
    out.to_parquet(os.path.join(folder, "player_crosswalk.parquet"), index=False)
    print(f"everyday names of {len(out)} players written to {folder}")


if __name__ == "__main__":
    main()
