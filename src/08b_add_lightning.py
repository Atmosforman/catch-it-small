"""Step 08b: add lightning columns to the feature table (stage 3).

WHAT THIS SCRIPT DOES
    For every row of the feature table (one cell on one day), it counts the
    lightning flashes that struck near the cell in the days before. Lightning
    starts about 1 in 10 recorded summer fires. No other column says where
    storms struck: the weather columns show dryness, not ignition sources.

    The columns go to their OWN file, in the same row order as the feature
    table. Step 08's output stays unchanged, and step 09 joins the two files by
    position (it checks that cell_id and date match row by row).

    There is NO predictive model in this step. It counts and sums.

    The design was approved on 2026-11-25, before any result was seen
    (docs/Project Status.md, "Lightning feature design"). Its settings are
    fixed: do not tune them on the test years.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/08b_add_lightning.py              pilot region
    .venv/bin/python -I src/08b_add_lightning.py statewide    all of California

    It takes about 1 minute.

INPUTS
    data/processed/features_<region>.parquet             (step 08) only cell_id and date are read
    data/processed/grid.parquet                          (step 02) cell center positions
    data/interim/lightning_tiles_daily_statewide.parquet (step 01b) flashes per 0.1-degree tile per UTC day
    data/interim/fpa_fod_ca_matched.parquet              (step 05) fire causes, for the check in part 5

OUTPUTS
    data/processed/lightning_<region>.parquet      cell_id, date and the four columns below
    outputs/tables/lightning_check_<region>.csv    training years only: how often lightning-caused
                                                   fires and other fires had lightning nearby

COLUMNS (flash counts; empty for rows after 2020, the last year of lightning data)
    ltg_tile_prev   flashes in the cell's own tile on the day before
    ltg_3x3_prev    flashes in the cell's tile and its 8 neighbors on the day before
    ltg_3x3_3d      the same 9 tiles, summed over the 3 days before
    ltg_3x3_7d      the same 9 tiles, summed over the 7 days before

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. The cell's tile is the 0.1-degree tile that holds the cell's center,
       found by rounding, exactly as step 01b chose the tiles to download.
    2. "The day before" is the UTC day before the row's date. A UTC day ends
       at 5 pm California summer time. So every flash used struck before the
       forecast day began: the forecast never sees its own day. The cost:
       storms after 5 pm reach the model one day late.
    3. The 9-tile block (about 30 by 30 km) catches strikes just across the
       edge of the cell's own 10 km tile.
    4. The 3- and 7-day sums are there because a lightning fire can smolder
       for days before anyone finds it.
    5. A tile with no flashes on a day counts as 0. The service answers an
       empty tile-year with a summary only (step 01b), so "no row" means none.
    6. The pilot region uses the statewide lightning table. Pilot cells are
       statewide study cells, so their tiles were all downloaded.

KNOWN LIMITS
    - Step 01b downloaded only tiles that hold a study cell. At the edge of the
      study area some neighbor tiles are missing; they count as 0, so the
      9-tile columns there run a little low.
    - NOAA's public tile counts are cloud-to-ground flashes. We have not
      confirmed they hold every flash of the full lightning network.
    - Lightning data ends in 2020. The pilot's satellite-label run (2021 to
      2025) cannot use these columns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Settings (fixed by the approved design; do not tune on test years)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
TABLES = ROOT / "outputs" / "tables"

REGION = sys.argv[1] if len(sys.argv) > 1 else "pilot"
assert REGION in ("pilot", "statewide"), "region must be 'pilot' or 'statewide'"
LIGHTNING_LAST_YEAR = 2020        # step 01b downloaded 2012 to 2020
WINDOWS = (3, 7)                  # days summed back from the day before (method choice 4)
TRAIN_YEARS = range(2012, 2018)   # the check in part 5 looks at training years only

# ---------------------------------------------------------------------------
# 1. Rows of the feature table, and each row's tile
# ---------------------------------------------------------------------------
keys = pq.read_table(PROCESSED / f"features_{REGION}.parquet", columns=["cell_id", "date"]).to_pandas()
print(f"Feature table '{REGION}': {len(keys):,} rows")

grid = pd.read_parquet(PROCESSED / "grid.parquet", columns=["cell_id", "lon", "lat"]).set_index("cell_id")
centers = grid.loc[keys.cell_id.unique()]
# Tiles as whole numbers of tenths of a degree, so they compare exactly.
# Rounding first to 0.1 matches step 01b (method choice 1).
cell_tx = pd.Series(np.rint(np.round(centers.lon.values, 1) * 10).astype(int), index=centers.index)
cell_ty = pd.Series(np.rint(np.round(centers.lat.values, 1) * 10).astype(int), index=centers.index)

# ---------------------------------------------------------------------------
# 2. Flashes per tile per UTC day, as a dense table (tiles x days)
# ---------------------------------------------------------------------------
lightning = pd.read_parquet(INTERIM / "lightning_tiles_daily_statewide.parquet")
lightning["tx"] = np.rint(lightning.tile_lon.values * 10).astype(int)
lightning["ty"] = np.rint(lightning.tile_lat.values * 10).astype(int)
lightning["day"] = pd.to_datetime(lightning.day).dt.normalize()

# Every downloaded tile, with or without flashes: the tiles of all statewide
# study cells (step 01b's rule: SRA share above one half).
study = pd.read_parquet(PROCESSED / "grid.parquet", columns=["lon", "lat", "sra_frac"])
study = study[study.sra_frac > 0.5]
downloaded = sorted(set(zip(np.rint(np.round(study.lon.values, 1) * 10).astype(int),
                            np.rint(np.round(study.lat.values, 1) * 10).astype(int))))
tile_index = {t: i for i, t in enumerate(downloaded)}
print(f"Downloaded tiles: {len(downloaded):,}. Tile-days with lightning: {len(lightning):,}, "
      f"{int(lightning.flashes.sum()):,} flashes")
assert set(zip(lightning.tx, lightning.ty)) <= set(tile_index), "lightning in a tile that was not downloaded"
missing = [t for t in zip(cell_tx, cell_ty) if t not in tile_index]
assert not missing, f"{len(missing)} cells sit in a tile that was not downloaded"

first_day = pd.Timestamp(f"{min(TRAIN_YEARS)}-01-01")
days = pd.date_range(first_day, f"{LIGHTNING_LAST_YEAR}-12-31")
assert lightning.day.min() >= first_day and lightning.day.max() <= days[-1]
own = np.zeros((len(downloaded), len(days)), dtype=np.int64)
np.add.at(own, (lightning[["tx", "ty"]].apply(tuple, axis=1).map(tile_index).values,
                (lightning.day.values - first_day.to_datetime64()) // np.timedelta64(1, "D")),
          lightning.flashes.values)
assert own.sum() == lightning.flashes.sum()

# The 9-tile block of each tile: its own flashes plus those of the neighbors
# that were downloaded (method choice 3; missing neighbors count as 0).
block = np.zeros_like(own)
n_missing_neighbors = 0
for (tx, ty), i in tile_index.items():
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            j = tile_index.get((tx + dx, ty + dy))
            if j is None:
                n_missing_neighbors += 1
            else:
                block[i] += own[j]
print(f"Tiles with all 8 neighbors downloaded: "
      f"{sum(all((tx+dx, ty+dy) in tile_index for dx in (-1,0,1) for dy in (-1,0,1)) for tx, ty in tile_index):,} "
      f"of {len(tile_index):,}")

# Running totals along the days, so each window sum is one subtraction.
# running[:, k] = flashes on days 0 .. k-1.
running = np.concatenate([np.zeros((len(downloaded), 1), dtype=np.int64), block.cumsum(axis=1)], axis=1)

# ---------------------------------------------------------------------------
# 3. The four columns, row by row
# ---------------------------------------------------------------------------
row_tile = np.array([tile_index[t] for t in zip(cell_tx.loc[keys.cell_id].values, cell_ty.loc[keys.cell_id].values)])
prev_day = (keys.date.values.astype("datetime64[D]") - np.timedelta64(1, "D"))   # method choice 2
k = (prev_day - first_day.to_datetime64().astype("datetime64[D]")).astype(int)
known = keys.date.dt.year.values <= LIGHTNING_LAST_YEAR
assert (k[known] >= max(WINDOWS) - 1).all(), "a window reaches before the first downloaded day"
k_safe = np.where(known, k, 0)

columns = {
    "ltg_tile_prev": own[row_tile, k_safe],
    "ltg_3x3_prev": block[row_tile, k_safe],
}
for w in WINDOWS:
    # Days k-w+1 .. k, which is running[k+1] - running[k-w+1].
    columns[f"ltg_3x3_{w}d"] = running[row_tile, k_safe + 1] - running[row_tile, k_safe + 1 - w]

out = pd.DataFrame({"cell_id": keys.cell_id.values, "date": keys.date.values})
for name, values in columns.items():
    values = values.astype("float32")
    values[~known] = np.nan          # no lightning data after 2020
    out[name] = values
print(f"Rows with lightning data: {known.sum():,} of {len(out):,}")

# ---------------------------------------------------------------------------
# 4. Check: recompute a sample of rows a different way, straight from the
#    lightning table with date filters, and compare
# ---------------------------------------------------------------------------
rng = np.random.default_rng(8)                 # fixed seed
sample = rng.choice(np.flatnonzero(known), size=min(3000, known.sum()), replace=False)
# Oversample rows with lightning nearby, where a mistake would show.
with_ltg = np.flatnonzero(known & (out.ltg_3x3_7d.values > 0))
sample = np.concatenate([sample, rng.choice(with_ltg, size=min(1000, len(with_ltg)), replace=False)])
by_tile = {t: g.set_index("day").flashes for t, g in lightning.groupby(["tx", "ty"])}
for r in sample:
    cid, d = keys.cell_id.iat[r], keys.date.iat[r].normalize()
    tx, ty = cell_tx[cid], cell_ty[cid]
    def flashes(tiles, start, end):
        return sum(s[(s.index >= start) & (s.index <= end)].sum()
                   for t in tiles if (s := by_tile.get(t)) is not None)
    nine = [(tx + dx, ty + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    one = pd.Timedelta(days=1)
    expected = {"ltg_tile_prev": flashes([(tx, ty)], d - one, d - one),
                "ltg_3x3_prev": flashes(nine, d - one, d - one),
                "ltg_3x3_3d": flashes(nine, d - 3 * one, d - one),
                "ltg_3x3_7d": flashes(nine, d - 7 * one, d - one)}
    for name, value in expected.items():
        assert out[name].iat[r] == value, f"row {r} {name}: {out[name].iat[r]} vs {value}"
print(f"Check passed: {len(sample):,} rows recomputed from the lightning table match exactly")

table = pa.Table.from_pandas(out, preserve_index=False)
pq.write_table(table, PROCESSED / f"lightning_{REGION}.parquet")
print(f"Wrote data/processed/lightning_{REGION}.parquet: {len(out):,} rows, {len(columns)} lightning columns")

summary = out.loc[known, list(columns)].describe(percentiles=[0.5, 0.9, 0.99]).T
summary["share_above_0"] = (out.loc[known, list(columns)] > 0).mean().values
print("\nColumns (rows with lightning data):")
print(summary.round(3).to_string())

# ---------------------------------------------------------------------------
# 5. Check that the columns mean something, on TRAINING YEARS ONLY:
#    lightning-caused fires should have lightning nearby far more often than
#    other fires. The test years stay unseen.
# ---------------------------------------------------------------------------
fires = pd.read_parquet(INTERIM / "fpa_fod_ca_matched.parquet", columns=["cell_id", "discovery", "NWCG_GENERAL_CAUSE"])
fires["date"] = pd.to_datetime(fires.discovery).dt.normalize()
fires = fires[fires.date.dt.year.isin(list(TRAIN_YEARS))]
fires["cause"] = np.where(fires.NWCG_GENERAL_CAUSE.eq("Natural"), "lightning (natural)", "other or unknown")
rows = out[out.date.dt.year.isin(list(TRAIN_YEARS))]
fires = fires.merge(rows, on=["cell_id", "date"], how="inner")      # fires on rows of the table
check = fires.groupby("cause").agg(fires=("cell_id", "size"),
                                   share_ltg_3x3_prev=("ltg_3x3_prev", lambda s: (s > 0).mean()),
                                   share_ltg_3x3_7d=("ltg_3x3_7d", lambda s: (s > 0).mean()))
all_rows = pd.DataFrame({"fires": [np.nan],
                         "share_ltg_3x3_prev": [(rows.ltg_3x3_prev > 0).mean()],
                         "share_ltg_3x3_7d": [(rows.ltg_3x3_7d > 0).mean()]}, index=["all cell-days"])
check = pd.concat([check, all_rows]).round(3)
TABLES.mkdir(parents=True, exist_ok=True)
check.to_csv(TABLES / f"lightning_check_{REGION}.csv")
print(f"\nShare with lightning nearby, training years {min(TRAIN_YEARS)}-{max(TRAIN_YEARS)} "
      f"(wrote outputs/tables/lightning_check_{REGION}.csv):")
print(check.to_string())
