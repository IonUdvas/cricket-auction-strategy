"""
International debuts from the players' Cricbuzz profiles, for the input `capped`.

    python -m pipelines.scrape_debuts

The capped flag of the auction files is empty for 2018 to 2021, so it is worked out from the debut
dates instead. Cricbuzz numbers its profiles with the playerId of the auction files, so nobody has
to be matched by name. The players of all rosters that cricbuzz_debuts does not have yet are
fetched, and the table with them added is written to the output folder. The pages are kept, so a
run that stopped goes on where it was. It needs a session with internet access (on Kaggle:
Settings, Internet).

A profile lists, for every format, the debut and the last match:

    t20
    Debut          vs South Africa, 2023-08-30, Kingsmead
    Last Played    vs Bangladesh, 2026-06-21, ...

so the parser walks through the text and gives each date to the format and the kind it saw last.
"""

import os
import random
import re
import time

import pandas as pd

import data_sources as ds
from input_creation_2.seasons import AUCTION_DATES

URL = "https://www.cricbuzz.com/profiles/{}/="         # without a last part the address does not exist
HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept-Language": "en-US,en;q=0.9"}
SECONDS_BETWEEN, TRIES = 1.5, 3

FORMATS = {"test": "test", "tests": "test", "odi": "odi", "odis": "odi", "t20": "t20i", "t20i": "t20i", "t20is": "t20i", "ipl": "ipl"}
KINDS = {"debut": "{}_debut", "last played": "last_{}", "last match": "last_{}", "last": "last_{}"}
FIELDS = [k.format(f) for k in ("{}_debut", "last_{}") for f in ("test", "odi", "t20i", "ipl")]
# After one of these headings a date is no longer about a match (born, rankings, news).
OTHER_PARTS = {"born", "birth place", "height", "role", "batting style", "bowling style", "personal information", "career information",
               "rankings", "icc ranking", "batting career summary", "bowling career summary", "nickname", "teams"}
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def parse_date(text):
    """The first date in `text` as YYYY-MM-DD, or None."""
    for pattern, order in ((r"([A-Za-z]{3})[a-z]*\s+(\d{1,2}),?\s+(\d{4})", (3, 1, 2)), (r"(\d{1,2})\s+([A-Za-z]{3})[a-z]*\s+(\d{4})", (3, 2, 1)),
                           (r"(\d{4})-(\d{2})-(\d{2})", (1, 2, 3))):
        m = re.search(pattern, text)
        if m:
            year, month, day = (m.group(i) for i in order)
            month = MONTHS.get(month.lower()) if month.isalpha() else int(month)
            if month:
                return f"{int(year):04d}-{month:02d}-{int(day):02d}"
    return None


def parse_profile(html):
    """{field: date or None} for FIELDS, and the name on the page."""
    out = dict.fromkeys([*FIELDS, "profile_name"])
    title = re.search(r"<h1[^>]*>(.{0,120}?)</h1>", html, flags=re.I | re.S)
    if title:
        out["profile_name"] = " ".join(re.sub(r"<[^>]+>", " ", title.group(1)).split()) or None
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.I | re.S)
    form = kind = None
    for part in filter(None, map(str.strip, re.split(r"<[^>]+>", text))):
        word = " ".join(re.sub(r"[^a-z0-9 ]", " ", part.lower()).split()) if len(part) <= 40 else ""
        if word in OTHER_PARTS:
            form = kind = None
        elif word in FORMATS:
            form, kind = FORMATS[word], None
        elif word in KINDS:
            kind = KINDS[word]
        elif form:
            date = parse_date(part)
            if date:
                field = (kind or KINDS["debut"]).format(form)       # the page puts the debut first
                out[field], kind = out[field] or date, None
    return out


def fetch(player, folder, session):
    """The page of `player`, from `folder` if it is there. None if there is none or it cannot be read."""
    path = os.path.join(folder, f"{player}.html")
    if os.path.exists(path):
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    for attempt in range(TRIES):
        page = session.get(URL.format(player), headers=HEADERS, timeout=20)
        time.sleep((attempt + 1) * SECONDS_BETWEEN + random.random())
        if page.status_code == 200 and page.text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(page.text)
            return page.text
        print(f"  player {player}: HTTP {page.status_code}")
        if page.status_code == 404:
            return None
    return None


def drop_impossible(debuts, born):
    """Blanks dates before the age of 12, in the future, and last matches before the debut. born: Series by playerId."""
    out, dates = debuts.copy(), {f: pd.to_datetime(debuts[f], errors="coerce") for f in FIELDS}
    birth = pd.to_datetime(out["playerId"].map(born), errors="coerce")
    for f, d in dates.items():
        bad = ((d - birth).dt.days < 365 * 12) | (d > pd.Timestamp.today())
        if f.startswith("last_"):
            bad |= d < dates[f"{f[5:]}_debut"]
        out[f] = out[f].mask(bad, None)
    return out


def main():
    import requests
    known = pd.read_csv(ds.find_file(ds.FILES["debuts"]))
    rosters = pd.concat([pd.read_csv(ds.auction_template("players").format(year=y)) for y in AUCTION_DATES], ignore_index=True)
    wanted = sorted(set(rosters["playerId"].astype(int)) - set(known["playerId"]))
    folder, session = ds.output_dir("cricbuzz_profiles"), requests.Session()
    print(f"{len(wanted)} players to fetch, about {len(wanted) * (SECONDS_BETWEEN + 0.5) / 60:.0f} minutes")
    pages = {p: fetch(p, folder, session) for p in wanted}
    new = pd.DataFrame([{"playerId": p, **parse_profile(html)} for p, html in pages.items() if html], columns=["playerId", *FIELDS, "profile_name"])
    print(f"{len(new)} profiles read, {int(new[FIELDS[:3]].notna().any(axis=1).sum())} with an international debut")
    born = pd.read_csv(ds.find_file(ds.FILES["archetypes"])).drop_duplicates("player_id").set_index("player_id")["date_of_birth"]
    path = os.path.join(ds.output_dir(), ds.FILES["debuts"])
    pd.concat([known, drop_impossible(new, born)], ignore_index=True)[known.columns].to_csv(path, index=False)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
