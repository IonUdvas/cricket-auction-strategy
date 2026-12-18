"""
Check that the engine reproduces the paper (arXiv v2) on the full men's dataset.

    python examples/verify_against_paper.py /path/to/t20-men.parquet

Fits with paper_compat=True on the paper's exact inputs (curated name merges off, raw
ground names) and compares against Tables S4, S9, 12, 13 and 11. Season / innings tables are used because they need no
cross-source name merging. Expected: every check within ±2 runs (backfitting stops at
50 sweeps, so the third decimal of some multipliers can differ). Takes ~2-3 minutes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
import cape
import cape.names

# Reproduce the paper's exact inputs: it was fitted before the curated name merges and on
# raw ground names. (For modelling, use the defaults: curated names + canonical venues.)
cape.names.CURATED_ALIASES_DISABLED = True
path = sys.argv[1] if len(sys.argv) > 1 else "t20-men.parquet"
df = cape.load_parquet(path, canonical_venues=False)
model, T = cape.fit(df, paper_compat=True, verbose=True)
ok = True


def check(label, got, want, tol):
    global ok
    good = abs(got - want) <= tol
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {label:46} got {got:9.4f}   paper {want}")


print("\nTable S4 — quality tiers (cut-points in runs/ball, and batters per tier)")
for k, want in enumerate([1.016, 1.103, 1.171, 1.241, 1.333], start=1):
    check(f"cut-point {k}", model.dar_models["qs"][k], want, 0.0006)
tiers = pd.Series(model.dar_models["tier_of"]).value_counts().sort_index().tolist()
for k, (got, want) in enumerate(zip(tiers, [1373, 1669, 2011, 2402, 1342, 943])):
    check(f"tier {k} batters", got, want, 0)

print("Table S9 — league dismissal hazard h̄ (full dataset)")
for (p, e), want in {(0, 0): .0448, (1, 0): .0471, (2, 0): .0905, (0, 1): .0475, (1, 1): .0502, (2, 1): .0876}.items():
    check(f"phase {p} innings {e + 1}", model.hbar[p, e], want, 0.00006)

ipl = T.index[df.loc[T.index, "competition"] == "Indian Premier League"]
season = df["match_date"].dt.year.rename("season")
print("Table 12 — IPL batting seasons (RAE, realDAR, xDAR, Impact)")
B = cape.batting_values(df, T, rows=ipl, by=[season])
for p, y, want in [("Vaibhav Suryavanshi", 2026, (254, 73, 79, 260)), ("Chris Gayle", 2011, (192, 38, 69, 223)),
                   ("Andre Russell", 2019, (170, 32, 82, 220)), ("Virat Kohli", 2016, (110, 46, 141, 205)),
                   ("AB de Villiers", 2016, (155, 46, 95, 204)), ("Rishabh Pant", 2018, (157, 54, 89, 192))]:
    r = B.loc[(p, y)]
    for k, w in zip(["RAE", "realDAR", "xDAR", "Impact"], want):
        check(f"{p} {y} {k}", r[k], w, 2.0)

print("Table 13 — IPL bowling seasons (−RAE, realDAR, xDAR, Impact)")
W = cape.bowling_values(df, T, rows=ipl, by=[season])
for p, y, want in [("Jasprit Bumrah", 2024, (159, 86, 83, 162)), ("Sunil Narine", 2013, (152, 61, 66, 148)),
                   ("Rashid Khan", 2020, (138, 73, 79, 132)), ("Mohammed Siraj", 2023, (114, 88, 80, 123))]:
    r = W.loc[(p, y)]
    for k, w in zip(["-RAE", "realDAR", "xDAR", "Impact"], want):
        check(f"{p} {y} {k}", -r["RAE"] if k == "-RAE" else r[k], w, 2.0)

print("Table 11 — IPL innings (RAE, cost = realDAR, credit = xDAR, Impact)")
d = df.loc[ipl]
inn = (d["match_uid"].astype(str) + "|" + d["innings"].astype(str)).rename("inn")
Bi = cape.batting_values(df, T, rows=ipl, by=[inn])
for p, date, want in [("Brendon McCullum", "2008-04-18", (60, 0, 17, 77)), ("Virender Sehwag", "2011-05-05", (55, 4, 15, 66)),
                      ("AB de Villiers", "2016-05-14", (53, 0, 11, 64))]:
    m = d[(d["batsman"] == p) & (d["match_date"] == pd.Timestamp(date))]
    r = Bi.loc[(p, inn.loc[m.index[0]])]
    for k, w in zip(["RAE", "realDAR", "xDAR", "Impact"], want):
        check(f"{p} {date} {k}", r[k], w, 2.0)

print(f"\nfit time {model.fit_seconds:.0f}s — {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
sys.exit(0 if ok else 1)
