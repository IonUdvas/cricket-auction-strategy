"""
What is known of a player besides his cricket, as of the day of each auction: his age, what he
was last paid, and whether he has played for his country.

All three are looked up strictly before the auction. Each comes with a flag for "not known".
"""

import numpy as np
import pandas as pd

from input_creation_2.money import parse_money

# International matches only. An IPL debut is not a cap.
DEBUTS = ("test_debut", "odi_debut", "t20i_debut")


def age(rows, birth_dates):
    """Years at the auction, and the flag. birth_dates: Series by playerId."""
    born = pd.to_datetime(rows["playerId"].map(birth_dates), errors="coerce")
    years = ((pd.to_datetime(rows["auction_date"]) - born).dt.days / 365.25).astype(float)
    return years.fillna(0.0), years.isna().astype(float)


def salary_history(earnings):
    """
    One row per player and season, from the earnings files: what each team paid him, retained
    players included. Each file is a snapshot of whole careers, so they overlap and agree.
    """
    d = pd.concat([e[["playerId", "Season", "Amount"]] for e in earnings], ignore_index=True)
    d = pd.DataFrame({"playerId": d["playerId"], "auction_year": pd.to_numeric(d["Season"], errors="coerce"),
                      "price": d["Amount"].apply(parse_money)}).dropna()
    d["auction_year"] = d["auction_year"].astype(int)
    return d.drop_duplicates(["playerId", "auction_year"]).sort_values(["auction_year", "playerId"]).reset_index(drop=True)


def last_salary(rows, history):
    """Lakh paid for the last season strictly before the auction's, and the flag for none."""
    left = rows[["playerId", "auction_year"]].reset_index(drop=True).rename_axis("row").reset_index().sort_values("auction_year")
    found = pd.merge_asof(left, history, on="auction_year", by="playerId", allow_exact_matches=False)
    price = found.set_index("row")["price"].sort_index().to_numpy()
    return np.nan_to_num(price, nan=0.0), np.isnan(price).astype(float)


def capped(rows, debuts):
    """
    1 if he had played for his country before the auction, and the flag for a player whose profile
    was never found. A player found without a debut and one whose debut came after the auction both
    get (0, 0): on the day of the auction nothing told them apart, and the flag must not either.
    """
    d = debuts.assign(playerId=pd.to_numeric(debuts["playerId"], errors="coerce")).dropna(subset=["playerId"])
    first = d[list(DEBUTS)].apply(pd.to_datetime, errors="coerce").min(axis=1)
    first.index = d["playerId"].to_numpy()
    first = first[~first.index.duplicated()]
    before = pd.to_datetime(rows["playerId"].map(first)) < pd.to_datetime(rows["auction_date"])
    return before.astype(float), (~rows["playerId"].isin(first.index)).astype(float)
