"""
Player-name canonicalisation — apply to the ball-by-ball frame BEFORE fitting the engine.

The dataset is merged from sources that name the same player differently:
  • abbreviated vs full — "V Kohli" / "Virat Kohli", "V Suryavanshi" /
    "Vaibhav Suryavanshi". Mapped abbreviated → full when (surname, first-initial)
    resolves to exactly ONE full name (ambiguous common surnames left untouched).
  • surname extensions  — maiden vs married/hyphenated names with the SAME first
    name, e.g. "Natalie Sciver" / "Natalie Sciver-Brunt", "Danni Wyatt" /
    "Danni Wyatt-Hodge". Mapped to the longer (hyphenated) form.
  • curated overrides   — hard cases the heuristics can't safely catch.

Canonical form = the full / longer name (nicer for display, and where the
richer ball-tracking rows live). Chains are resolved to a fixed point so
"V Sciver" → "Natalie Sciver" → "Natalie Sciver-Brunt" lands on the final name.
"""
from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

# ── Curated alias layer (cape/data/aliases_{gender}.csv) ────────────────────────────
# Built from teammate-overlap evidence (the two sources never share a match, but the same
# player has the same teammates) and reviewed by hand by the author (2026-12-04).
# Applied AFTER the heuristics below. Columns: variant, canonical, source.
CURATED_ALIASES_DISABLED = False
_ALIAS_DIR = Path(__file__).resolve().parent / "data"
# Row-level fixes where ONE source name covers TWO real players, split by date:
# (name, real player for rows on/before cutoff, cutoff). "Shehan Jayasuriya" rows up to 2012
# (Mumbai Indians 2008-10, Sri Lanka, BPL 2012) are Sanath Jayasuriya.
_ROW_RULES = {
    "men": [("Shehan Jayasuriya", "Sanath Jayasuriya", "2012-12-31")],
}


def _curated_aliases(gender: str) -> dict[str, str]:
    f = _ALIAS_DIR / f"aliases_{gender}.csv"
    if CURATED_ALIASES_DISABLED or not f.exists():
        return {}
    a = pd.read_csv(f)
    return dict(zip(a["variant"].astype(str), a["canonical"].astype(str)))

_ABBR_FIRST = re.compile(r"^[A-Z]{1,3}$")   # first token is pure initials, e.g. V, AD, MS

# Curated overrides applied last (winner on the right). Only for cases the
# automatic heuristics cannot safely resolve.
_OVERRIDES: dict[str, str] = {
    "Natalie Sciver": "Natalie Sciver-Brunt",
}


def _split(name: str) -> tuple[str, str]:
    """(first_token, remainder/surname)."""
    parts = str(name).strip().split()
    if len(parts) < 2:
        return (parts[0] if parts else "", "")
    return parts[0], " ".join(parts[1:])


def _resolve_chains(alias: dict[str, str]) -> dict[str, str]:
    """Follow A→B→C so every key maps to its final target (cycle-safe)."""
    resolved: dict[str, str] = {}
    for k in alias:
        seen = {k}
        cur = alias[k]
        while cur in alias and cur not in seen:
            seen.add(cur)
            cur = alias[cur]
        resolved[k] = cur
    return resolved


def build_alias_map(names) -> dict[str, str]:
    """Return {variant_name: canonical_name}, chains resolved."""
    uniq = [str(n) for n in pd.unique(pd.Series(list(names))) if str(n).strip()]

    # Index full-style names by (surname_lower, first_initial)
    full_index: dict[tuple[str, str], list[str]] = {}
    full_names: list[str] = []
    abbrevs: list[str] = []
    for n in uniq:
        first, rest = _split(n)
        if not rest:
            continue
        if _ABBR_FIRST.match(first):
            abbrevs.append(n)
        else:
            full_names.append(n)
            key = (rest.lower(), first[0].upper())
            full_index.setdefault(key, []).append(n)

    alias: dict[str, str] = {}

    # 1) abbreviated → unique full
    for ab in abbrevs:
        first, rest = _split(ab)
        cands = full_index.get((rest.lower(), first[0].upper()), [])
        if len(cands) == 1:
            alias[ab] = cands[0]

    # 2) surname extension: same first name, one surname is the hyphen/space
    #    extension of the other → map shorter to longer (maiden → married).
    by_first: dict[str, list[str]] = {}
    for n in full_names:
        first, _ = _split(n)
        by_first.setdefault(first.lower(), []).append(n)
    for grp in by_first.values():
        for a in grp:
            _, sa = _split(a)
            for b in grp:
                if a is b:
                    continue
                _, sb = _split(b)
                la, lb = sa.lower(), sb.lower()
                if lb != la and len(lb) > len(la) and lb[:len(la)] == la and lb[len(la)] in "- ":
                    # b extends a's surname → canonical is b (longer)
                    alias[a] = b

    # 3) curated overrides win
    for k, v in _OVERRIDES.items():
        if k in uniq:
            alias[k] = v

    return _resolve_chains(alias)


def canonicalize_player_names(df: pd.DataFrame,
                              cols=("batsman", "bowler", "dismissed_player"),
                              gender: str = "men") -> pd.DataFrame:
    """Map abbreviated player names to their unique full-name form, in place-ish."""
    if df is None or len(df) == 0:
        return df
    # Build the map from the union of all player-name columns present
    present = [c for c in cols if c in df.columns]
    if not present:
        return df
    all_names = pd.concat([df[c].astype("string") for c in present], ignore_index=True).dropna()
    alias = build_alias_map(all_names.tolist())
    for c in present:
        if alias:
            df[c] = df[c].map(alias).fillna(df[c])   # vectorised; non-aliased names preserved
    if CURATED_ALIASES_DISABLED:
        return df
    # date-scoped row fixes (one name used for two players)
    if "match_date" in df.columns:
        dates = pd.to_datetime(df["match_date"], errors="coerce")
        for name, real, cutoff in _ROW_RULES.get(gender, []):
            early = dates <= pd.Timestamp(cutoff)
            for c in present:
                df.loc[early & (df[c] == name), c] = real
    curated = _curated_aliases(gender)
    if curated:
        for c in present:
            df[c] = df[c].map(curated).fillna(df[c])
    return df
