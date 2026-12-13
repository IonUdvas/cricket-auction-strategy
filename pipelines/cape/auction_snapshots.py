"""
Leakage-free CAPE snapshots for auction modelling: one fit per auction, using only matches
played BEFORE that auction.

    python examples/auction_snapshots.py /path/to/t20-men.parquet out_dir 2024-11-24 2025-11-30 ...

For each auction date D it writes to out_dir/D/:
    batting.csv          player-level batting values over all T20 deliveries before D
    bowling.csv          player-level bowling values
    batting_by_ground.csv / bowling_by_ground.csv   the same split by venue (ground)
Columns: player, [ground], Balls, RAE, RAE/Ball, realDAR, xDAR, Impact, Impact/Ball.
No minimum-balls filter is applied; choose one downstream (thin samples are noisy).
Each fit takes ~1.5-2.5 minutes on the full men's corpus.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cape

path, out_dir, dates = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
if not dates:
    sys.exit("give one or more auction dates (YYYY-MM-DD)")
df = cape.load_parquet(path)

for date in dates:
    model, T = cape.fit(df, cutoff=date, verbose=True)        # fits on matches before `date`
    od = out_dir / date
    od.mkdir(parents=True, exist_ok=True)
    cape.batting_values(df, T).rename_axis("player").to_csv(od / "batting.csv")
    cape.bowling_values(df, T).rename_axis("player").to_csv(od / "bowling.csv")
    cape.batting_values(df, T, by=["ground"]).to_csv(od / "batting_by_ground.csv")
    cape.bowling_values(df, T, by=["ground"]).to_csv(od / "bowling_by_ground.csv")
    print(f"{date}: {model.n_legal_balls:,} balls, fit {model.fit_seconds:.0f}s -> {od}")
