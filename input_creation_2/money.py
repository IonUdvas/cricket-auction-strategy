"""
Money in the auction files, in lakh.

    "2.00 Cr", "2 CRORE", "2cr"      200.0
    "30.00 L", "30 LAKH", "30l"      30.0
    "--", "", None, NaN              None
    a bare number                    lakh, unless a unit is required
    anything else                    None, and added to `unparseable`

Amounts are rounded to two decimals of a lakh: 9.2 * 100 is 919.9999999999999, and bids are
compared with each other.
"""

import re

import pandas as pd

LAKH_PER_CRORE = 100.0

# Two decimals of a lakh is Rs 1,000 -- finer than any auction amount.
MONEY_DECIMALS = 2

# Anchored at both ends, so that nothing after the unit is ignored.
_MONEY = re.compile(
    r"^\s*([\d]+(?:\.\d+)?)\s*(CR|CRORE|CRORES|L|LAKH|LAKHS|LACS)?\s*$",
    re.IGNORECASE,
)

_CRORE_UNITS = {"CR", "CRORE", "CRORES"}
_LAKH_UNITS = {"L", "LAKH", "LAKHS", "LACS"}

# The spellings that mean "no price", as opposed to "unparseable".
_NULL_TOKENS = {"", "--", "-", "N/A", "NA", "NAN", "NONE", "TBD"}


def parse_money(value, require_unit=False, unparseable=None):
    """
    Money string -> float lakh, or None.

    unparseable: a list that gets every value that is neither "no price" nor an amount.
    """
    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return round(float(value), MONEY_DECIMALS)

    text = str(value).strip().replace(",", "")

    if text.upper() in _NULL_TOKENS:
        return None

    match = _MONEY.match(text)
    if match is None:
        if unparseable is not None:
            unparseable.append(value)
        return None

    amount = float(match.group(1))
    unit = (match.group(2) or "").upper()

    if unit in _CRORE_UNITS:
        return round(amount * LAKH_PER_CRORE, MONEY_DECIMALS)

    if unit in _LAKH_UNITS:
        return round(amount, MONEY_DECIMALS)

    # No unit at all.
    if require_unit:
        if unparseable is not None:
            unparseable.append(value)
        return None

    return round(amount, MONEY_DECIMALS)
