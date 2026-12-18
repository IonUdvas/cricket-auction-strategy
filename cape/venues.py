"""
Venue (ground) canonicalisation — the same ground appears under several spellings because
the dataset merges two sources: "Eden Gardens" / "Eden Gardens, Kolkata",
"M Chinnaswamy Stadium" / "M Chinnaswamy Stadium, Bengaluru" / "M. Chinnaswamy Stadium,
Bengaluru" / "M Chinnaswamy Stadium, Bangalore", …  Without merging, one venue is split into
partial records — fatal for venue clustering, and it also splits the RAE venue factor.

Conservative automatic rule (no fuzzy matching):
  1. normalise punctuation ("M." → "M", curly quotes, spaces, a leading "The");
  2. "Base, City[, Region]" variants of the same Base merge when they name the SAME city
     (city synonyms: Bangalore/Bengaluru, Chittagong/Chattogram, Port Elizabeth/Gqeberha …);
     a trailing segment that is itself ground-like ("…, Academy Ground") is not a city;
  3. the bare "Base" (no city) joins only if exactly one city exists for that Base and the
     bare rows are in the same country — so generic names ("County Ground", "National
     Stadium") that exist in several cities are left untouched;
  4. the canonical name is the most-used spelling that includes the city.
Renamed grounds (e.g. Feroz Shah Kotla → Arun Jaitley Stadium) are NOT merged
automatically; add confirmed ones to MANUAL_VENUES.
"""
from __future__ import annotations
import re
from collections import defaultdict
import pandas as pd

CITY_SYNONYMS = {
    "bangalore": "bengaluru", "chittagong": "chattogram", "port elizabeth": "gqeberha",
    "bombay": "mumbai", "madras": "chennai", "calcutta": "kolkata", "gurgaon": "gurugram",
    "trivandrum": "thiruvananthapuram", "baroda": "vadodara",
}
# Confirmed manual merges {variant: canonical} — renames the automatic rule cannot see.
MANUAL_VENUES: dict[str, str] = {}


_GROUNDISH = re.compile(r"\b(ground|oval|stadium|academy|nursery|park|club|field|no \d+)\b", re.I)


def _norm(s: str) -> str:
    s = str(s).replace("’", "'").replace("‘", "'").replace(".", "")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^the ", "", s, flags=re.I)


def _city(tail: str) -> str:
    c = tail.split(",")[0].strip().lower()
    return CITY_SYNONYMS.get(c, c)


def build_venue_map(df: pd.DataFrame) -> dict[str, str]:
    """{raw ground name: canonical venue name} for every ground that should be merged."""
    m = df[["ground", "country", "match_uid"]].drop_duplicates("match_uid") if "country" in df.columns \
        else df[["ground", "match_uid"]].drop_duplicates("match_uid").assign(country="")
    m = m[m["ground"].notna() & (m["ground"].astype(str).str.strip() != "")]
    uses = m.groupby("ground")["match_uid"].size()
    country = m.groupby("ground")["country"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")

    # group spellings by (normalised base, city); bare names by base
    with_city: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    bare: dict[str, list[str]] = defaultdict(list)
    for g in uses.index:
        n = _norm(g)
        parts = [p.strip() for p in n.split(",")]
        if len(parts) == 1:
            bare[n].append(g)
            continue
        # try the longest base that has a city after it: "A, B, City" -> base "A, B" or "A"
        base, tail = ", ".join(parts[:-1]), parts[-1]
        if _GROUNDISH.search(tail):            # "X, Academy Ground" is another ground, not a city
            bare[n].append(g)
            continue
        with_city[base][_city(tail)].append(g)

    # merge bases whose own form is "X, City" (e.g. "MA Chidambaram Stadium, Chepauk" vs
    # "MA Chidambaram Stadium, Chepauk, Chennai"): treat the shorter as the bare form
    for base in list(with_city):
        if base in bare:
            continue
        if base in {_norm(x) for x in uses.index}:
            bare[base].extend([g for g in uses.index if _norm(g) == base])

    mapping: dict[str, str] = {}
    for base, cities in with_city.items():
        if len(cities) != 1:
            # several cities: merge spellings within each city only, never the bare name
            groups = list(cities.values())
            bare_rows = []
        else:
            groups = [next(iter(cities.values()))]
            ctry = {country.get(g, "") for g in groups[0]}
            bare_rows = [b for b in bare.get(base, []) if country.get(b, "") in ctry or not country.get(b, "")]
        for i, grp in enumerate(groups):
            members = list(dict.fromkeys(grp + (bare_rows if i == 0 else [])))
            if len(members) < 2:
                continue
            canon = max(grp, key=lambda g: uses.get(g, 0))           # most-used WITH city
            for g in members:
                if g != canon:
                    mapping[g] = canon
    # punctuation-only twins among bare names ("M Chinnaswamy Stadium" vs "M. Chinnaswamy Stadium")
    for n, grp in bare.items():
        if len(grp) > 1 and not any(g in mapping for g in grp):
            canon = max(grp, key=lambda g: uses.get(g, 0))
            for g in grp:
                if g != canon:
                    mapping[g] = canon
    mapping.update(MANUAL_VENUES)
    # resolve chains
    for k in list(mapping):
        seen, v = {k}, mapping[k]
        while v in mapping and v not in seen:
            seen.add(v); v = mapping[v]
        mapping[k] = v
    return {k: v for k, v in mapping.items() if k != v}


_FROZEN = __import__("pathlib").Path(__file__).resolve().parent / "data" / "venues_{gender}.csv"


def load_venue_map(gender: str = "men") -> dict[str, str]:
    """The frozen, reviewed mapping shipped in cape/data/venues_{gender}.csv
    (generated by build_venue_map on the men's dataset; regenerate after a data refresh)."""
    f = __import__("pathlib").Path(str(_FROZEN).format(gender=gender))
    if not f.exists():
        return {}
    m = pd.read_csv(f)
    return dict(zip(m["variant"].astype(str), m["canonical"].astype(str)))


def canonicalize_venues(df: pd.DataFrame, mapping: dict[str, str] | None = None,
                        gender: str = "men") -> pd.DataFrame:
    """Replace `ground` with the canonical venue name (raw value kept in `ground_raw`).
    mapping=None uses the frozen file, falling back to build_venue_map(df)."""
    if "ground" not in df.columns:
        return df
    if mapping is None:
        mapping = load_venue_map(gender) or build_venue_map(df)
    df["ground_raw"] = df["ground"]
    df["ground"] = df["ground"].map(mapping).fillna(df["ground"])
    return df
