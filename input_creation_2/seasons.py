"""
The facts of every auction that are announced before it: date, purse, kind. Money in lakh.

A new auction is added here, and its year in data_sources.py.
"""

AUCTION_DATES = {
    2018: "2018-01-27",
    2019: "2018-12-18",
    2020: "2019-12-19",
    2021: "2021-02-18",
    2022: "2022-02-12",
    2023: "2022-12-23",
    2024: "2023-12-19",
    2025: "2024-11-24",
    2026: "2025-12-16",
    2027: "2026-12-16",
}

# What a team may spend on a whole squad.
AUCTION_MAX_PURSES = {
    2018: 8000, 2019: 8200, 2020: 8500, 2021: 8500, 2022: 9000,
    2023: 9500, 2024: 10000, 2025: 12000, 2026: 12500, 2027: 13000,
}

# Squads rebuilt from a few retained players. Every other auction is a mini auction.
MEGA_AUCTIONS = frozenset({2018, 2022, 2025})

# Prices of all seasons are put in the money of this one: times its purse, over the season's purse.
PRICE_REFERENCE_SEASON = 2026

# Purses going into the auction where the league published them. Elsewhere they are the full purse
# less what was paid for the players a team kept, which misses refunds for retirements and cash in trades.
OFFICIAL_PURSES = {
    2027: {"LSG": 5085, "KKR": 4165, "SRH": 4015, "DC": 3950, "CSK": 3405,
           "MI": 3025, "RR": 2705, "PBKS": 2460, "RCB": 1415, "GT": 905},
}

# Auctions whose recorded times are the order of calling, with every bid affordable in that order.
# In the others some rows were edited afterwards, and auction_order.py puts those back in place.
CALLED_IN_TIME_ORDER = frozenset({2027})


def auction_kind(year):
    return "mega" if int(year) in MEGA_AUCTIONS else "mini"
