"""
Runs Above Expected (RAE) — contextual, multiplicative expected-runs model (paper Section 3).

`expected(ball)` is what an average batter (the cohort) would be expected to score
on a ball in the same situation. It is a product of factors, each a cell ratio shrunk
toward 1.0 by a data-estimated empirical-Bayes pseudo-count (eq. 4-7), estimated by
backfitting (Gauss-Seidel on the Poisson log-likelihood, eq. 3) cycled up to 50 sweeps:

    expected = base
             × scenario[(phase, innings)]        situational scoring level
             × era[(year, phase)]                temporal scoring inflation (e.g. post-2023 spike)
             × wicket[(phase, wickets_fallen)]    fall-of-wickets pressure (exact count)
             × bowler_type[(phase, bowler_type)]  pace vs spin difficulty by phase
             × venue[(ground, year_bucket)]       pitch, via temporal locality
             [× bowler[bowler]]                   opposition bowler quality (batter RAE only)
             [× batter[batsman]]                  opposition batter quality (bowler RAE only)

Only ALWAYS-available columns are used (phase, innings, year, wickets_fallen,
bowler_type_grp, ground, bowler, batsman) so tracked and untracked matches are
measured identically (line/length never enter the expected model).

RAE = actual − expected. The two opposition factors are estimated symmetrically
off the same shared core and applied ONE at a time, never together:
  • BATTER RAE → pass `opponent="bowler"`: expectation rises against a good bowler,
    so beating a great bowler earns more.
  • BOWLER RAE → pass `opponent="batter"`: expectation rises against a good batter,
    so containing a great batter earns more (and feasting on tail-enders earns
    less). Applying the bowler's OWN factor here would cancel the very skill being
    measured, hence the opposition factor is the batter's, not the bowler's.
  • `opponent=None` uses the shared core only (scenario…venue).
"""
from __future__ import annotations
import pandas as pd
import numpy as np

# Fixed hyperparameters (paper Table S1). The wicket factor is conditioned on the EXACT
# number of wickets fallen (0..10, one cell each); venue cells are 3-year buckets.
RAE_WICKET_BANDS = [(w, w) for w in range(11)]
RAE_VENUE_BUCKET = 3

_GRAND_MEAN_KEY = "__grand__"
# Factor keys stored in the lookup dict.
_F_SCENARIO = "__scenario__"
_F_ERA      = "__era__"
_F_WICKET   = "__wicket__"
_F_BTYPE    = "__btype__"
_F_VENUE    = "__venue__"
_F_BOWLER   = "__bowler__"
_F_BATTER   = "__batter__"


def _year_series(df: pd.DataFrame) -> pd.Series:
    """Best-effort calendar year per row (from 'year' col, else match_date)."""
    if "year" in df.columns:
        yr = pd.to_numeric(df["year"], errors="coerce")
        if yr.notna().any():
            return yr
    if "match_date" in df.columns:
        return pd.to_datetime(df["match_date"], errors="coerce").dt.year
    return pd.Series(np.nan, index=df.index)


def _wkt_band(w) -> str:
    try:
        w = int(w)
    except (TypeError, ValueError):
        w = 0
    for lo, hi in RAE_WICKET_BANDS:
        if lo <= w <= hi:
            return f"{lo}-{hi}"
    return f"{RAE_WICKET_BANDS[-1][0]}+"


def _context_keys(df: pd.DataFrame) -> dict:
    """Build the per-row factor key Series (shared by build + apply)."""
    yr     = _year_series(df).fillna(0).astype(int)
    phase  = df["phase"].fillna("").astype(str) if "phase" in df.columns else pd.Series("", index=df.index)
    inn    = pd.to_numeric(df.get("innings", 1), errors="coerce").fillna(1).astype(int)
    wkts   = pd.to_numeric(df.get("wickets_fallen", 0), errors="coerce").fillna(0)
    band   = wkts.map(_wkt_band)
    btype  = df["bowler_type_grp"].fillna("").astype(str) if "bowler_type_grp" in df.columns else pd.Series("", index=df.index)
    ground = df["ground"].fillna("").astype(str) if "ground" in df.columns else pd.Series("", index=df.index)
    bucket = (yr // RAE_VENUE_BUCKET * RAE_VENUE_BUCKET).astype(int)
    idx = df.index
    return {
        _F_SCENARIO: pd.Series(list(zip(phase, inn)),    index=idx),
        _F_ERA:      pd.Series(list(zip(yr, phase)),     index=idx),
        _F_WICKET:   pd.Series(list(zip(phase, band)),   index=idx),
        _F_BTYPE:    pd.Series(list(zip(phase, btype)),  index=idx),
        _F_VENUE:    pd.Series(list(zip(ground, bucket)),index=idx),
    }


_FACTOR_ORDER = [
    (_F_SCENARIO, "scenario"),
    (_F_ERA,      "era"),
    (_F_WICKET,   "wicket"),
    (_F_BTYPE,    "bowler_type"),
    (_F_VENUE,    "venue"),
]


def _eb_pseudocount(ratio: np.ndarray, n_c: np.ndarray, E_c: np.ndarray,
                    run_var: float, base: float) -> tuple[float, float]:
    r"""Empirical-Bayes shrinkage strength κ for one factor, estimated from the data.

    Model: the raw cell ratios γ̂_c estimate true multipliers θ_c with
    cross-sectional mean 1 and between-cell variance τ². The sampling variance of
    each ratio is v_c = Var(r)·n_c / (Σe_c)², so it is calibrated to the ACTUAL
    (overdispersed, non-Poisson) run variance rather than assuming Poisson. We
    estimate τ² by the DerSimonian–Laird method of moments (the James–Stein /
    Morris empirical-Bayes MoM also used for the player-level scores), then convert
    to the pseudo-count of \eqref{eq:rae_shrink}: since v_c ≈ (Var(r)/base²)/n_c,
    the cell shrinkage weight τ²/(τ²+v_c) equals n_c/(n_c+κ) with

        κ = Var(r) / (base² · τ²)   ( within-cell noise ÷ between-cell signal ).

    A factor with large genuine heterogeneity (τ² big) gets a small κ (trust the
    data); one whose spread is mostly sampling noise (τ² → 0) gets κ → ∞ (shrink to
    the neutral multiplier 1). Returns (κ, τ²).
    """
    C = len(ratio)
    if C < 2 or run_var <= 0 or base <= 0:
        return 1e6, 0.0
    v = np.maximum(run_var * n_c / (E_c ** 2), 1e-12)
    w = 1.0 / v
    sw = float(w.sum())
    gbar = float((w * ratio).sum() / sw)
    Q = float((w * (ratio - gbar) ** 2).sum())
    denom = sw - float((w ** 2).sum()) / sw
    tau2 = max(0.0, (Q - (C - 1)) / denom) if denom > 0 else 0.0
    if tau2 <= 1e-12:
        return 1e6, 0.0
    kappa = run_var / (base ** 2 * tau2)
    return float(np.clip(kappa, 1.0, 1e6)), tau2


def build_rae_lookup(df: pd.DataFrame, max_sweeps: int = 50, tol: float = 1e-5) -> dict:
    """Fit the multiplicative expected-runs factor model by backfitting iterated to
    convergence, separately for each evaluation role.

    Two joint fits are produced. For BATTER evaluation the five context factors
    (scenario…venue) and the bowler-opposition factor are cycled together by sequential
    residualisation until the fitted expectation stops changing — the unique joint
    maximum-likelihood fit of the concave Poisson log-linear model, each factor being
    re-estimated against the product of all the others. For BOWLER evaluation the same
    context factors are co-fit with the batter-opposition factor. The batter-evaluation
    core is stored at the top level (with `_F_BOWLER`); the bowler-evaluation core under
    `__core_bwl__` (with `_F_BATTER`); `compute_rae_series` selects by `opponent`. Each
    factor's shrinkage strength is estimated by empirical Bayes (see _eb_pseudocount);
    `tol` is the per-sweep max relative change in the fitted mean. The fitted κ and τ²
    per factor and the per-role sweep counts are stored under `__kappa__` / `__tau2__` /
    `__sweeps__` for reporting.
    """
    df = df[df["is_legal_ball"] == True].copy()
    df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0.0)
    n = len(df)
    base = float(df["runs_off_bat"].mean()) if n else 0.0
    lookup: dict = {_GRAND_MEAN_KEY: base}
    if n == 0 or base <= 0:
        return lookup

    r = df["runs_off_bat"].to_numpy(dtype=float)
    run_var = float(r.var())                             # overdispersion-aware noise scale
    keys = _context_keys(df)
    kappa_meta: dict = {}
    tau2_meta: dict = {}

    def _fit(codes: np.ndarray, valid: np.ndarray, C: int,
             offset: np.ndarray, sname: str) -> np.ndarray:
        # per-cell multiplier = Σruns / Σoffset, shrunk toward 1.0 by a data-estimated
        # empirical-Bayes pseudo-count κ. `offset` is the product of all OTHER factors;
        # rows with a missing key (code -1) are excluded and later left at multiplier 1.
        cv = codes[valid]
        Se = np.bincount(cv, weights=offset[valid], minlength=C)
        Sr = np.bincount(cv, weights=r[valid], minlength=C)
        nc = np.bincount(cv, minlength=C).astype(float)
        pos = Se > 0
        ratio = np.ones(C, dtype=float)
        ratio[pos] = Sr[pos] / Se[pos]
        if int(pos.sum()) >= 2:
            kappa, tau2 = _eb_pseudocount(ratio[pos], nc[pos], Se[pos], run_var, base)
        else:
            kappa, tau2 = 1e6, 0.0
        kappa_meta[sname] = kappa; tau2_meta[sname] = tau2
        shrunk = np.ones(C, dtype=float)
        m = nc > 0
        shrunk[m] = (nc[m] * ratio[m] + kappa) / (nc[m] + kappa)   # toward 1.0
        return shrunk

    def _apply(codes: np.ndarray, valid: np.ndarray, shrunk: np.ndarray) -> np.ndarray:
        row = np.ones(len(codes), dtype=float)
        row[valid] = shrunk[codes[valid]]
        return row

    # factorise each core factor's key once (integer codes for fast bincount)
    core_codes, core_valid, core_labels = {}, {}, {}
    for fkey, _ in _FACTOR_ORDER:
        c, u = pd.factorize(keys[fkey], sort=False)
        core_codes[fkey] = c.astype(np.intp)
        core_valid[fkey] = c >= 0
        core_labels[fkey] = u

    def _opp_codes(colname: str):
        c, u = pd.factorize(df[colname].fillna("").astype(str), sort=False)
        return c.astype(np.intp), (c >= 0), len(u), u

    def _fit_chain(chain):
        # chain: list of (name, codes, valid, C). Cycle Gauss–Seidel updates over the
        # factors, each re-estimated against the product of all the others, until the
        # per-sweep max relative change in the fitted mean falls below `tol`. Returns
        # the per-cell multiplier arrays (aligned with `chain`) and the sweep count.
        F = len(chain)
        gam_row = [np.ones(n) for _ in range(F)]
        cells_c = [None] * F
        exp_c = np.full(n, base, dtype=float)                  # = base * Π gam_row
        sweeps_c = 0
        for sweep in range(max_sweeps):
            sweeps_c = sweep + 1
            max_rel = 0.0
            for i, (name, codes, valid, C) in enumerate(chain):
                offset = exp_c / gam_row[i]                    # divide out this factor
                shrunk = _fit(codes, valid, C, offset, name)
                new_row = _apply(codes, valid, shrunk)
                new_exp = offset * new_row
                d = float(np.abs(new_exp - exp_c).max()) / base
                if d > max_rel:
                    max_rel = d
                cells_c[i] = shrunk; gam_row[i] = new_row; exp_c = new_exp
            if max_rel < tol:
                break
        return cells_c, sweeps_c

    core_chain = [(sname, core_codes[fkey], core_valid[fkey], len(core_labels[fkey]))
                  for fkey, sname in _FACTOR_ORDER]
    nf = len(_FACTOR_ORDER)

    # BATTER evaluation: context + bowler-opposition, fit jointly to convergence.
    bat_chain = list(core_chain)
    if "bowler" in df.columns:
        bc, bv, bC, bu = _opp_codes("bowler")
        bat_chain.append(("bowler", bc, bv, bC))
    bat_cells, sw_bat = _fit_chain(bat_chain)
    for j, (fkey, _) in enumerate(_FACTOR_ORDER):
        lookup[fkey] = dict(zip(list(core_labels[fkey]), bat_cells[j].tolist()))
    if "bowler" in df.columns:
        lookup[_F_BOWLER] = dict(zip(list(bu), bat_cells[nf].tolist()))

    # BOWLER evaluation: context + batter-opposition, fit jointly to convergence.
    bwl_chain = list(core_chain)
    if "batsman" in df.columns:
        wc, wv, wC, wu = _opp_codes("batsman")
        bwl_chain.append(("batter", wc, wv, wC))
    bwl_cells, sw_bwl = _fit_chain(bwl_chain)
    lookup["__core_bwl__"] = {
        fkey: dict(zip(list(core_labels[fkey]), bwl_cells[j].tolist()))
        for j, (fkey, _) in enumerate(_FACTOR_ORDER)
    }
    if "batsman" in df.columns:
        lookup[_F_BATTER] = dict(zip(list(wu), bwl_cells[nf].tolist()))

    lookup["__kappa__"] = kappa_meta
    lookup["__tau2__"] = tau2_meta
    lookup["__sweeps__"] = {"batter": sw_bat, "bowler": sw_bwl}
    return lookup


def compute_rae_series(df: pd.DataFrame, lookup: dict,
                        phase_weight: dict | None = None,
                        opponent: str | None = None) -> pd.Series:
    """Ball-level RAE for every row in df (vectorised).

    `phase_weight`: RESERVED hook for a future, statistically-estimated leverage
        weight {phase: multiplier} applied symmetrically to RAE. Currently UNUSED
        (always None) — phase/situational difficulty is already handled inside
        expected() via the scenario/era/wicket/bowler_type factors, so no editorial
        phase weights are applied to either batters or bowlers.
    `opponent`: "bowler" multiplies the expectation by opposition-bowler quality
        (use for BATTER RAE); "batter" multiplies by opposition-batter quality
        (use for BOWLER RAE); None uses the shared core only.
    """
    base = lookup.get(_GRAND_MEAN_KEY, 0.0)
    keys = _context_keys(df)
    # Role-specific converged core: bowler evaluation uses its own core (co-fit with the
    # batter-opposition factor); batter evaluation and the neutral default use the
    # top-level core (co-fit with the bowler-opposition factor).
    core = lookup.get("__core_bwl__") if opponent == "batter" else None
    expected = pd.Series(base, index=df.index, dtype=float)
    for fkey, _ in _FACTOR_ORDER:
        f = core.get(fkey) if core is not None else lookup.get(fkey)
        if f:
            expected = expected * keys[fkey].map(f).fillna(1.0)

    if opponent == "bowler" and lookup.get(_F_BOWLER) and "bowler" in df.columns:
        bf = lookup[_F_BOWLER]
        bowler = df["bowler"].fillna("").astype(str)
        expected = expected * bowler.map(bf).fillna(1.0)
    elif opponent == "batter" and lookup.get(_F_BATTER) and "batsman" in df.columns:
        bf = lookup[_F_BATTER]
        batsman = df["batsman"].fillna("").astype(str)
        expected = expected * batsman.map(bf).fillna(1.0)

    runs = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0).astype(float)
    rae  = runs - expected
    if "is_legal_ball" in df.columns:
        rae = rae.where(df["is_legal_ball"].fillna(False).astype(bool), 0.0)
    if phase_weight and "phase" in df.columns:
        pvals = df["phase"].fillna("").astype(str)
        rae = rae * pvals.map(lambda p: float(phase_weight.get(p, 1.0)))
    return rae
