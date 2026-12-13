"""
One-time player x venue Impact build for an auction (run once at the start of the auction work).

    python pipelines/cape/build_venue_model.py /path/to/t20-men.parquet 2025-12-16 out_dir \
        [--venues "M Chinnaswamy Stadium, Bengaluru" ...] [--min-balls 300]

Fits CAPE on matches strictly before the cutoff (~2 min), clusters venues by character
(spin advantage, new-ball seam, death-overs pace), learns how much the type effect and the
player's own record at that kind of ground should count (split-half inside the pre-cutoff
data), and writes to out_dir:
    venue_model_<cutoff>.pkl        the model: VenueImpactModel.load(path).score/leaderboard/table
    venue_clusters_<cutoff>.csv     one row per cluster: auto name, traits, example grounds
    venue_character_<cutoff>.csv    every ground: cluster, core flag, trait values
    player_venue_<role>_<cutoff>.csv  long table player x venue: score and its parts
The per-ball data is private: keep out_dir out of the repo.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from input_creation_2.cape_features.snapshots import load_cape_deliveries  # noqa: E402
from input_creation_2.cape_features.venue_model import VenueImpactModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("cutoff")
ap.add_argument("out_dir")
ap.add_argument("--venues", nargs="*", default=None,
                help="limit the long tables to these grounds (default: grounds with >= 5000 balls)")
ap.add_argument("--era-years", type=float, default=None,
                help="cluster each ground per period of this many years (default: whole history)")
ap.add_argument("--min-balls", type=int, default=300, help="career balls for a player to be listed")
a = ap.parse_args()

df = load_cape_deliveries(a.data)
m = VenueImpactModel.build(df, a.cutoff, cfg={"era_years": a.era_years})
out = Path(a.out_dir)
m.save(str(out))
if m.calibration:
    for role, c in m.calibration.items():
        print(f"{role}: lambda={c['lambda']:.2f} mu={c['mu']:.2f} "
              f"type {c['type_mse_pct']:+.2f}% personal {c['personal_mse_pct']:+.2f}% "
              f"full {c['full_mse_pct']:+.2f}% MSE vs overall")
venues = a.venues
if venues is None:
    nb = m.profile.attrs["n_balls"]
    venues = [v for v in m.current_keys() if nb.get(m.key(v), 0) >= 5000]
for role in ("bat", "bowl"):
    t = m.table(role, venues, min_balls=a.min_balls)
    t.round(5).to_csv(out / f"player_venue_{role}_{m.cutoff}.csv", index=False)
    print(role, len(t), "rows")
print(m.clusters_summary.to_string())
