"""Step 04: flag fire events that start on cropland (and record land cover).

WHAT THIS SCRIPT DOES
    A satellite cannot tell a wildfire from a farmer burning a field. Both are
    hot pixels. This script looks up what the land is at each event's ignition
    point, using the LANDFIRE fuel map, and flags events that start on
    agricultural land. Those are mostly planned field burns, not wildfires.

    There is NO predictive model in this step. It reads a map and applies one
    fixed rule.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/04_flag_land_cover.py

INPUTS
    data/raw/landfire/LF2016_FBFM40_CONUS.zip   (step 01) fuel map, 30 m pixels
    data/processed/ignitions.parquet            (step 03) one row per fire event

OUTPUTS
    data/processed/ignitions_flagged.parquet    the same events plus land-cover columns
    outputs/tables/land_cover_flags.csv         how many events each flag marks
    data/interim/landfire/LF2016_FBFM40_CONUS.tif   working copy of the map (2.4 GB)

COLUMNS ADDED
    fuel_code_at_point   fuel code of the pixel under the ignition point
    ag_share             share of the surrounding square that is agriculture
    urban_share          share that is urban / developed
    water_barren_share   share that is water, snow / ice or bare ground
    burnable_share       share that carries a burnable fuel class
    cropland_flag        True if ag_share >= CROPLAND_MIN_SHARE
    urban_flag           True if urban_share >= URBAN_MIN_SHARE (information only)

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. We look at a square around the point, not at one pixel. A satellite
       detection is located to about 375 m, so the single 30 m pixel under the
       point is often not the pixel that burned. The square is 750 m wide
       (25 x 25 pixels), which is about one satellite pixel.
    2. The rule is "half the square or more is agriculture". The script also
       prints the count under other thresholds, so the choice can be judged.
    3. Nothing is deleted. Flags are columns. Later steps decide what to drop.
    4. The fuel map is from 2016 and is used for all years 2012-2025. Farmland
       changes slowly, so this is acceptable for a cropland rule.

KNOWN LIMITS
    - LANDFIRE classes some farmland (pasture, some orchards) as grass, not as
      agriculture. Those field burns are NOT flagged here.
    - Prescribed burns in forest (for example autumn pile burns) are on
      burnable land and are NOT flagged. No public statewide record of them
      is used in this project.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_ZIP = ROOT / "data" / "raw" / "landfire" / "LF2016_FBFM40_CONUS.zip"
TIF_IN_ZIP = "LF2016_FBFM40_CONUS/Tif/LF2016_FBFM40_CONUS.tif"
WORK_TIF = ROOT / "data" / "interim" / "landfire" / "LF2016_FBFM40_CONUS.tif"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

HALF_WIDTH_PX = 12            # 12 pixels each side + the center = 25 x 25 pixels = 750 m
CROPLAND_MIN_SHARE = 0.5      # the cropland rule: agriculture covers half the square or more
URBAN_MIN_SHARE = 0.5

# LANDFIRE "FBFM40" fuel codes. Codes 91-99 are land that does not carry
# wildfire. Codes 101 and above are burnable fuel models (grass, shrub, timber).
CODE_URBAN = 91
CODE_SNOW_ICE = 92
CODE_AGRICULTURE = 93
CODE_WATER = 98
CODE_BARREN = 99
FIRST_BURNABLE_CODE = 101

# ---------------------------------------------------------------------------
# 1. Unpack a working copy of the fuel map (once)
# ---------------------------------------------------------------------------
# Reading scattered points from a file that is compressed inside a zip is very
# slow. We unpack the map into data/interim/. The raw zip is not changed.
with zipfile.ZipFile(RAW_ZIP) as z:
    expected_size = z.getinfo(TIF_IN_ZIP).file_size
    if not WORK_TIF.exists() or WORK_TIF.stat().st_size != expected_size:
        print(f"Unpacking the fuel map ({expected_size / 1e9:.1f} GB) to {WORK_TIF.relative_to(ROOT)} ...")
        WORK_TIF.parent.mkdir(parents=True, exist_ok=True)
        with z.open(TIF_IN_ZIP) as src, WORK_TIF.open("wb") as dst:
            while chunk := src.read(1 << 24):
                dst.write(chunk)
    assert WORK_TIF.stat().st_size == expected_size, "the unpacked map has the wrong size"

# ---------------------------------------------------------------------------
# 2. Read the events and find each ignition point on the map
# ---------------------------------------------------------------------------
events = pd.read_parquet(PROCESSED / "ignitions.parquet")
print(f"Fire events read: {len(events):,}")

side = 2 * HALF_WIDTH_PX + 1
n = len(events)
fuel_at_point = np.zeros(n, dtype=np.int32)
ag_share, urban_share = np.zeros(n), np.zeros(n)
water_barren_share, burnable_share = np.zeros(n), np.zeros(n)

with rasterio.open(WORK_TIF) as src:
    print(f"Fuel map: {src.width:,} x {src.height:,} pixels of {src.res[0]:.0f} m, projection {src.crs.to_string()}")
    # The map uses its own coordinate system (EPSG:5070). Convert each
    # ignition point from latitude / longitude into it, then into a pixel
    # row and column.
    to_map = Transformer.from_crs(4326, src.crs, always_xy=True)
    mx, my = to_map.transform(events.longitude.values, events.latitude.values)
    rows, cols = rasterio.transform.rowcol(src.transform, mx, my)
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= HALF_WIDTH_PX) & (rows < src.height - HALF_WIDTH_PX) \
        & (cols >= HALF_WIDTH_PX) & (cols < src.width - HALF_WIDTH_PX)
    assert inside.all(), f"{(~inside).sum()} ignition points fall outside the fuel map"

    # Visit the points in map order (top to bottom). Neighboring points then
    # reuse the same part of the file, which is much faster.
    for i in np.lexsort((cols, rows)):
        square = src.read(1, window=Window(cols[i] - HALF_WIDTH_PX, rows[i] - HALF_WIDTH_PX, side, side))
        fuel_at_point[i] = square[HALF_WIDTH_PX, HALF_WIDTH_PX]
        ag_share[i] = (square == CODE_AGRICULTURE).mean()
        urban_share[i] = (square == CODE_URBAN).mean()
        water_barren_share[i] = np.isin(square, [CODE_SNOW_ICE, CODE_WATER, CODE_BARREN]).mean()
        # "nodata" pixels (ocean, outside the US) are stored as a large number.
        # They must not count as burnable.
        burnable_share[i] = ((square >= FIRST_BURNABLE_CODE) & (square != src.nodata)).mean()

events["fuel_code_at_point"] = fuel_at_point
events["ag_share"] = ag_share
events["urban_share"] = urban_share
events["water_barren_share"] = water_barren_share
events["burnable_share"] = burnable_share
events["cropland_flag"] = events.ag_share >= CROPLAND_MIN_SHARE
events["urban_flag"] = events.urban_share >= URBAN_MIN_SHARE

# ---------------------------------------------------------------------------
# 3. Save, and print the counts
# ---------------------------------------------------------------------------
events.to_parquet(PROCESSED / "ignitions_flagged.parquet", index=False)
print(f"Wrote data/processed/ignitions_flagged.parquet: {len(events):,} rows (no events removed)")

print("\nHow the cropland count changes with the threshold (share of the square that is agriculture):")
for threshold in (0.1, 0.25, 0.5, 0.75, 0.9):
    marker = "  <-- rule used" if threshold == CROPLAND_MIN_SHARE else ""
    print(f"    ag_share >= {threshold:.0%}: {(events.ag_share >= threshold).sum():>7,} events{marker}")
print(f"    pixel under the point is agriculture: {(events.fuel_code_at_point == CODE_AGRICULTURE).sum():,} events")

events["season"] = events.in_season.map({True: "June-Nov", False: "Dec-May"})
events["study_population"] = events.in_season & (events.sra_frac > 0.5)


def flag_table(e, by, label):
    """Events, and the number and share each flag marks, grouped by one column."""
    t = e.groupby(by).agg(events=("event_id", "size"),
                          cropland_flag=("cropland_flag", "sum"),
                          cropland_share=("cropland_flag", "mean"),
                          urban_flag=("urban_flag", "sum"),
                          mean_burnable_share=("burnable_share", "mean"))
    t.index = t.index.astype(str)
    t.index.name = "group"
    t.insert(0, "grouped_by", label)
    return t


table = pd.concat([
    flag_table(events.assign(all="all events"), "all", "all events 2012-2025"),
    flag_table(events, "season", "season"),
    flag_table(events, "main_jurisdiction", "jurisdiction of the cell"),
    flag_table(events[events.study_population].assign(all="all"), "all", "STUDY POPULATION (June-Nov, SRA-majority)"),
])
TABLES.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES / "land_cover_flags.csv")
print("\nEvents marked by each flag:")
print(table.to_string(formatters={"cropland_share": "{:.1%}".format, "mean_burnable_share": "{:.1%}".format}))
