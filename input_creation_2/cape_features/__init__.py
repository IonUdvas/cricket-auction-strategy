"""CAPE (RAE / Impact) player x venue model.

venue_model.py is the entry point: venues are clustered by character (spin
advantage, new-ball seam, death-overs pace) and each player gets a venue score =
overall Impact/ball + learned type effect at that kind of ground + learned
personal record there. Not wired into the auction model yet.

Every table is built from a CAPE fit on matches strictly before the cutoff
(see snapshots.py). venues.py and players.py hold the building blocks
(profiles, shrinkage, similarity, player style clusters)."""
