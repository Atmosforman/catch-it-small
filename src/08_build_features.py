"""Step 08: build the feature table (one row per study cell per day).

WHAT THIS SCRIPT DOES
    It builds the table the forecast model learns from. One row is one grid
    cell on one day. Each row holds
      - the weather of the DAY BEFORE (10 gridMET variables),
      - stage 2: weather means over the 3 and 7 days before, days since rain,
        and the cell's past fire rate from earlier years,
      - fixed traits of the cell (fuel, housing, roads, recreation places),
      - calendar columns,
      - two labels: 1 if a fire started in that cell on that day, by two
        different sources (see LABELS below).

    There is NO predictive model in this step. It joins and reshapes data.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/08_build_features.py              pilot region
    .venv/bin/python -I src/08_build_features.py statewide    all of California (stage 3)

INPUTS
    data/processed/grid.parquet                     (step 02) cells, units, pilot region
    data/raw/gridmet/<variable>/<variable>_<year>.nc (step 01) daily weather
    data/interim/landfire/LF2016_FBFM40_CONUS.tif   (step 04) fuel map, 30 m
    data/raw/census/tl_2020_06_tabblock20.zip       (step 01) Census blocks with housing counts
    data/interim/roads/roads_<region>.parquet       (step 07) drivable roads
    data/interim/recreation/recreation_<region>.parquet  (step 07b) campgrounds, picnic sites, trailheads
    data/processed/ignition_labels.parquet          (step 06) satellite fire events and label flags
    data/interim/fpa_fod_ca_matched.parquet         (step 05) recorded wildfires (USFS FPA FOD) with their cell
    data/interim/fpa_fod/FPA_FOD_20221014.sqlite    (step 05) the full wildfire record, 1992-2020, for the past fire rate

OUTPUTS
    data/processed/features_<region>.parquet        the feature table
    data/processed/cell_traits_<region>.parquet     the fixed traits, one row per cell
    outputs/tables/features_summary_<region>.csv    range and missing values of every column
    outputs/tables/features_label_check_<region>.csv  weather on label days against other days

ROWS
    Cells: SRA-majority cells of the region that have weather data.
    Days:  June 1 to September 30 (the training season, see
           docs/Known Limitations - Labels.md). Pilot: 2012 to 2025.
           Statewide: 2012 to 2020, the years of the recorded-wildfire label
           (method choice 12).

COLUMNS
    Keys      cell_id, date, year, unit_code
    Weather   <variable>_prev = the value on the day before `date`:
              vs_prev      wind speed, m/s
              wind_dir_sin_prev, wind_dir_cos_prev   wind direction (see choice 3)
              tmmx_prev    maximum temperature, degrees C
              rmin_prev    minimum relative humidity, percent
              vpd_prev     vapor pressure deficit, kPa (dryness of the air)
              pr_prev      precipitation, mm
              fm100_prev, fm1000_prev   moisture of dead fuel, percent
              erc_prev     energy release component (how hot a fire would burn)
              bi_prev      burning index
    Recent weather (stage 2; method choice 10)
              <v>_mean3d, <v>_mean7d   mean of the 3 or 7 days before `date`
                           (day D-1 back to D-3 or D-7), for v = erc, vpd,
                           tmmx (degrees C) and vs
              days_since_rain   days from the last day with at least 2.5 mm
                           of rain (on or before D-1) to `date`. 1 means it
                           rained the day before.
    Past fires (stage 2; method choice 11)
              past_fires_cell   recorded summer wildfires per season in the
                                cell, mean of the 10 seasons before the row's year
              past_fires_10km   the same, within 10 km of the cell center
    Calendar  day_of_year, month, day_of_week (0 = Monday)
    Holidays  july4_day          1 on July 4
              july4_window       1 on July 3, 4 and 5 (fireworks)
              labor_day_weekend  1 on the Saturday, Sunday and Monday of Labor Day
                                 (outdoor recreation)
    Traits    sra_frac, fuel_* shares, housing_units, housing_units_10km,
              population, road_dist_km, major_road_dist_km, road_km
    Recreation (step 07b; method choice 9)
              camp_sites_10km      campgrounds within 10 km of the cell center
              picnic_fire_10km     picnic sites, fire rings and barbecue spots within 10 km
              trailheads_10km      trailheads within 10 km
              boat_launches_10km   boat launches within 10 km
              camp_site_dist_km    distance to the nearest campground
    Holiday x place (method choice 9)
              holiday_any            1 on July 3 to 5 or Labor Day weekend
              holiday_x_camp_sites   holiday_any x log(1 + camp_sites_10km)
              holiday_x_trailheads   holiday_any x log(1 + trailheads_10km)
              july4_x_population     july4_window x log(1 + population)
    Labels, satellite (step 06; the main label until 2026-11-18)
              label          1 if a satellite fire event started here on this day
              n_events       how many (almost always 0 or 1)
              label_2plus    1 if such an event has 2 or more satellite detections
                             (used for a robustness run)
    Labels, recorded wildfires (USFS FPA FOD; the main label from 2026-11-18)
              rec_label          1 if a recorded wildfire was discovered here on this day
              rec_n_events       how many
              rec_n_events_10ac  how many of them reached 10 acres or more
              These are EMPTY for years after RECORD_LAST_YEAR, because the
              record ends there. Empty means "not known", not "no fire".

LABELS
    The team chose the recorded-wildfire label on 2026-11-18 (option 1A in
    docs/Decision - Forecast Signal Options.md). It is the only label used
    for training from then on. The satellite label is kept as a second
    outcome: the fires that grew large enough for a satellite to see.

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. PRIOR-DAY WEATHER ONLY. A duty chief decides in the morning, before the
       day's weather is known. So the row for day D holds the weather of day
       D-1, and every stage 2 weather column ends on day D-1 too. Same-day
       weather was tested on Nov 15 and was no better.
    2. The past fire rate (stage 2) uses earlier years only, or it would leak
       the answer. See choice 11.
    3. Wind direction is an angle: 359 degrees and 1 degree are almost the same
       direction but far apart as numbers. It is stored as sine and cosine,
       which have no such jump.
    4. Fuel shares come from a 20 x 20 lattice of points in each cell, read
       from the 2016 fuel map. The 2016 map avoids leaking 2024-2025 burn scars.
    5. Housing: each Census block goes to the cell that holds the block's
       interior point (a point the Census places inside every block).
       housing_units_10km adds the cells whose centers are within 10 km. It
       uses ALL California cells, so homes just outside the region count.
    6. Road distance is measured from the cell center to the nearest POINT of
       a road, not to the road line. Road points are close together, so the
       error is small against a 4 km cell.
    7. All rows are kept. Nothing is sampled. The table fits in memory.
    8. HOLIDAYS. The team added them on 2026-11-18 (fireworks, outdoor
       recreation). Only holidays inside June to September are used: July 4
       and Labor Day. Memorial Day is in May. Juneteenth became a federal
       holiday in 2021, after the recorded-wildfire label ends, so the model
       could not learn it. A holiday flag has the same value in every cell on
       a day, so it can only change WHICH CELLS rank highest if the model
       learns that holidays matter more in some places than in others.
    9. RECREATION (team request, 2026-11-18). The counts tell the model where
       people gather outdoors. The "holiday x place" columns are 0 on normal
       days. On holidays they carry the place value, so even a linear model
       can learn that a holiday raises the risk more near campgrounds
       (campfires) or near homes (fireworks).
    10. RECENT WEATHER (stage 2, 2026-11-23). Fuels dry over days, not
        hours, so the model also sees the 3-day and 7-day means of fire
        danger, dryness, heat and wind. Days since rain uses a 2.5 mm cutoff
        (about 0.1 inch), because light drizzle does not wet fuels. The count
        starts on January 1 of the same year: if a cell had no such rain
        since then, the value equals the day of the year (a cap). The script
        prints how many rows that affects.
    11. PAST FIRE RATE (stage 2, 2026-11-23). The rate for a row of year Y
        counts recorded wildfires (June to September, all causes) in the 10
        seasons before Y. It never includes year Y or later. The script stops
        if a window breaks that rule. A fixed 10-season window gives every
        row the same amount of history. The record starts in 1992, so even
        2012 has 10 seasons behind it. Rows after 2020 use 2011 to 2020,
        because the record ends there. Summer fire counts near the region
        are steady from 1992 (1,400 to 2,700 a season), so the early years
        do not look under-reported.
    12. STATEWIDE (stage 3, 2026-11-24). The region is the first argument.
        Statewide rows stop in 2020: later years have no recorded-wildfire
        label, and leaving them out keeps the table small enough for the
        8 GB laptop. Satellite events after 2020 are then outside the table
        and are left out of the satellite label. To save memory, the joins
        in part 7 look values up by row position instead of merging tables,
        and the check tables are computed column by column. The results are
        the same as before; the pilot rerun on 2026-11-24 reproduced the
        earlier files exactly.

KNOWN LIMITS
    - The label has the weaknesses described in docs/Known Limitations - Labels.md.
    - Housing is from the 2020 Census and roads are from a 2026 map. Both are
      used for all years 2012-2025.
"""
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import xarray as xr
from pyproj import Transformer
from rasterio.windows import Window
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

REGION = sys.argv[1] if len(sys.argv) > 1 else "pilot"      # must match step 07
assert REGION in ("pilot", "statewide"), "region must be 'pilot' or 'statewide'"
YEARS = range(2012, 2026) if REGION == "pilot" else range(2012, 2021)   # method choice 12
SEASON_START, SEASON_END = "06-01", "09-30"     # month-day, both included
MIN_SRA_SHARE = 0.5                    # study cells: SRA share above this
GRIDMET_VARS = ["vs", "th", "tmmx", "rmin", "vpd", "pr", "fm100", "fm1000", "erc", "bi"]
N_GRID_COLUMNS = 1386                  # columns of the full gridMET grid (for cell_id)
FUEL_LATTICE = 20                      # 20 x 20 points per cell (method choice 4)
NEAR_KM = 10                           # radius for housing_units_10km
RECORD_LAST_YEAR = 2020                # the wildfire record (FPA FOD, 6th edition) ends here
RECORD_FIRST_YEAR = 1992               # ... and starts here
# Stage 2 (method choices 10 and 11)
LAG_VARS = ["erc", "vpd", "tmmx", "vs"]   # fire danger, dryness, heat, wind
LAG_DAYS = [3, 7]                         # means over the 3 and 7 days before the date
WET_MM = 2.5                              # "rain" for days_since_rain: 2.5 mm (about 0.1 inch), a usual wetting-rain cutoff
PAST_YEARS = 10                           # the past fire rate uses the 10 seasons before the row's year
FPA_SQLITE = INTERIM / "fpa_fod" / "FPA_FOD_20221014.sqlite"   # unzipped by step 05

FUEL_TIF = INTERIM / "landfire" / "LF2016_FBFM40_CONUS.tif"
ROADS = INTERIM / "roads" / f"roads_{REGION}.parquet"
BLOCKS = RAW / "census" / "tl_2020_06_tabblock20.zip"
RECREATION = INTERIM / "recreation" / f"recreation_{REGION}.parquet"
RECREATION_COUNTS = {"camp_site": "camp_sites_10km", "picnic_fire": "picnic_fire_10km",
                     "trailhead": "trailheads_10km", "boat_launch": "boat_launches_10km"}

# LANDFIRE "FBFM40" fuel codes, grouped. The model gets the share of each group.
FUEL_GROUPS = {
    "fuel_grass": range(101, 110),          # GR1-GR9
    "fuel_grass_shrub": range(121, 125),    # GS1-GS4
    "fuel_shrub": range(141, 150),          # SH1-SH9
    "fuel_timber_understory": range(161, 166),   # TU1-TU5
    "fuel_timber_litter": range(181, 190),  # TL1-TL9
    "fuel_slash": range(201, 205),          # SB1-SB4
    "fuel_urban": [91],
    "fuel_agriculture": [93],
    "fuel_water_snow_barren": [92, 98, 99],
}
MAJOR_ROADS = {"motorway", "trunk", "primary", "secondary", "tertiary",
               "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}

for needed in (FUEL_TIF, ROADS, RECREATION, FPA_SQLITE):
    if not needed.exists():
        raise SystemExit(f"ERROR: {needed.relative_to(ROOT)} is missing. Run the earlier steps first.")

# ---------------------------------------------------------------------------
# 1. The study cells
# ---------------------------------------------------------------------------
grid = pd.read_parquet(PROCESSED / "grid.parquet")
in_region = grid.pilot_region if REGION == "pilot" else pd.Series(True, index=grid.index)
candidates = grid[in_region & (grid.sra_frac > MIN_SRA_SHARE)]
cells = candidates[candidates.has_weather].sort_values("cell_id").reset_index(drop=True)
print(f"Region '{REGION}': SRA-majority cells {len(candidates):,}, with weather data {len(cells):,} (used)")
n_cells = len(cells)

# ---------------------------------------------------------------------------
# 2. Weather of the day before, recent averages and days since rain
# ---------------------------------------------------------------------------
# Each gridMET file covers the whole US for one variable and one year. We read
# only the rectangle around the study cells, for the whole year, then pick the
# cells out of it. The whole year is needed for the averages over earlier days
# and for days since rain (method choice 10).
iy0, iy1 = cells.iy.min(), cells.iy.max()
ix0, ix1 = cells.ix.min(), cells.ix.max()
row_in_box, col_in_box = (cells.iy - iy0).values, (cells.ix - ix0).values

dates_by_year = {y: pd.date_range(f"{y}-{SEASON_START}", f"{y}-{SEASON_END}") for y in YEARS}
n_rows = n_cells * sum(len(d) for d in dates_by_year.values())
weather = {}
for v in GRIDMET_VARS:
    parts = {"prev": []} | {f"mean{k}": [] for k in LAG_DAYS} | ({"dry": []} if v == "pr" else {})
    for y in YEARS:
        prior = dates_by_year[y] - pd.Timedelta(days=1)          # the day before each row's date
        with xr.open_dataset(RAW / "gridmet" / v / f"{v}_{y}.nc") as ds:
            name = [k for k in ds.data_vars if ds[k].ndim == 3][0]
            box = ds[name].isel(lat=slice(iy0, iy1 + 1), lon=slice(ix0, ix1 + 1))
            # Safety checks: the file must start on January 1 and hold every
            # day we need, and its cell positions must be the ones the grid was
            # built from.
            file_days = pd.DatetimeIndex(box.day.values)
            assert file_days[0] == pd.Timestamp(y, 1, 1) and (file_days.diff()[1:] == pd.Timedelta(days=1)).all(), \
                f"{v}_{y}: the file's days are not January 1 onward without gaps"
            assert np.allclose(ds.lat.values[cells.iy], cells.lat) and np.allclose(ds.lon.values[cells.ix], cells.lon), \
                f"{v}_{y}: cell positions differ from the grid"
            year_values = box.values[:, row_in_box, col_in_box].astype("float64")   # shape: days of the year x cells
        pos = file_days.get_indexer(prior)                       # position of each "day before" in the file
        assert (pos >= max(LAG_DAYS) - 1).all(), f"{v}_{y}: not enough earlier days for the averages"
        # float32 as in the pilot version, so the pilot columns reproduce exactly.
        parts["prev"].append(year_values[pos].astype("float32"))
        if v in LAG_VARS:
            # Mean of the k days before the row's date (day D-1 back to day D-k).
            # A running sum makes each mean one subtraction.
            running = np.vstack([np.zeros((1, n_cells)), np.cumsum(year_values, axis=0)])
            for k in LAG_DAYS:
                parts[f"mean{k}"].append((running[pos + 1] - running[pos + 1 - k]) / k)
        if v == "pr":
            # Days since rain: the row's date minus the last day, on or before
            # day D-1, with at least WET_MM of rain. If no such day since
            # January 1, the count runs from December 31 of the year before
            # (a cap, method choice 10).
            day_number = np.arange(len(file_days))[:, None]
            last_wet = np.maximum.accumulate(np.where(year_values >= WET_MM, day_number, -1), axis=0)
            parts["dry"].append((pos[:, None] + 1) - last_wet[pos])
    for kind, chunks in parts.items():
        if chunks:
            weather[v if kind == "prev" else f"{v}_{kind}"] = np.concatenate(chunks).ravel()   # order: year, day, cell
    print(f"    weather {v:<7s} read: {weather[v].size:,} values, missing {np.isnan(weather[v]).sum():,}, "
          f"range {np.nanmin(weather[v]):.2f} to {np.nanmax(weather[v]):.2f}")
    assert weather[v].size == n_rows

all_dates = np.concatenate([d.values for d in dates_by_year.values()])
table = pd.DataFrame({
    "cell_id": np.tile(cells.cell_id.values, len(all_dates)),
    "date": np.repeat(all_dates, n_cells),
})
table["year"] = table.date.dt.year.astype("int16")
table["unit_code"] = np.tile(cells.unit_code.values, len(all_dates))
table["vs_prev"] = weather["vs"]
direction = np.radians(weather["th"])                 # method choice 3
table["wind_dir_sin_prev"] = np.sin(direction)
table["wind_dir_cos_prev"] = np.cos(direction)
table["tmmx_prev"] = weather["tmmx"] - 273.15         # kelvin to degrees C
for v in ("rmin", "vpd", "pr", "fm100", "fm1000", "erc", "bi"):
    table[f"{v}_prev"] = weather[v]
# Stage 2: means over the days before (method choice 10).
for v in LAG_VARS:
    for k in LAG_DAYS:
        values = weather[f"{v}_mean{k}"]
        # kelvin to degrees C; stored as 32-bit numbers, as part 7 did before (method choice 12)
        table[f"{v}_mean{k}d"] = (values - 273.15 if v == "tmmx" else values).astype("float32")
table["days_since_rain"] = weather["pr_dry"].astype("int16")
capped = table.days_since_rain.values == table.date.dt.day_of_year.values
print(f"Days since rain (at least {WET_MM} mm): median {table.days_since_rain.median():.0f}, max "
      f"{table.days_since_rain.max()}. Rows with no such rain since January 1 (capped): {capped.sum():,} ({capped.mean():.2%})")
del weather
table["day_of_year"] = table.date.dt.day_of_year.astype("int16")
table["month"] = table.date.dt.month.astype("int8")
table["day_of_week"] = table.date.dt.day_of_week.astype("int8")

# Holidays (method choice 8). A holiday is known in advance, so the flag is for
# the day itself, not the day before.
month, day = table.date.dt.month, table.date.dt.day
table["july4_day"] = ((month == 7) & (day == 4)).astype("int8")
table["july4_window"] = ((month == 7) & day.between(3, 5)).astype("int8")
# Labor Day is the first Monday of September. Its weekend is the Saturday,
# Sunday and Monday. The Monday falls on September 1 to 7, so the Saturday
# falls on August 30 to September 5.
labor_monday = table.date.dt.year.map(
    {y: pd.Timestamp(y, 9, 1) + pd.Timedelta(days=(7 - pd.Timestamp(y, 9, 1).day_of_week) % 7) for y in YEARS})
days_before_monday = (labor_monday - table.date).dt.days
table["labor_day_weekend"] = days_before_monday.between(0, 2).astype("int8")
print(f"Holiday rows: July 4 {int(table.july4_day.sum()):,}, July 3-5 {int(table.july4_window.sum()):,}, "
      f"Labor Day weekend {int(table.labor_day_weekend.sum()):,} "
      f"(Labor Day dates: {', '.join(d.strftime('%Y-%m-%d') for d in sorted(set(labor_monday)))})")
print(f"Weather table: {len(table):,} rows = {n_cells:,} cells x {len(all_dates):,} days")

# ---------------------------------------------------------------------------
# 3. Fixed cell traits: fuel
# ---------------------------------------------------------------------------
traits = cells[["cell_id", "unit_code", "lat", "lon", "x_m", "y_m", "sra_frac"]].copy()
res = 1 / 24                                          # cell size in degrees
offsets = ((np.arange(FUEL_LATTICE) + 0.5) / FUEL_LATTICE - 0.5) * res
off_lon, off_lat = np.meshgrid(offsets, offsets)
fuel = {g: np.zeros(n_cells) for g in FUEL_GROUPS}
fuel_nodata = np.zeros(n_cells)
with rasterio.open(FUEL_TIF) as src:
    to_map = Transformer.from_crs(4326, src.crs, always_xy=True)
    for i, (lon, lat) in enumerate(zip(cells.lon.values, cells.lat.values)):
        mx, my = to_map.transform((lon + off_lon).ravel(), (lat + off_lat).ravel())
        r, c = rasterio.transform.rowcol(src.transform, mx, my)
        r, c = np.asarray(r), np.asarray(c)
        # Read the small rectangle of the map that holds all lattice points,
        # then look up each point in it.
        block = src.read(1, window=Window(c.min(), r.min(), c.max() - c.min() + 1, r.max() - r.min() + 1))
        codes = block[r - r.min(), c - c.min()]
        fuel_nodata[i] = (codes == src.nodata).mean()
        for g, group_codes in FUEL_GROUPS.items():
            fuel[g][i] = np.isin(codes, list(group_codes)).mean()
for g in FUEL_GROUPS:
    traits[g] = fuel[g]
share_sum = traits[list(FUEL_GROUPS)].sum(axis=1)
print(f"Fuel shares read for {n_cells:,} cells ({FUEL_LATTICE ** 2} points each). "
      f"Sum of the groups per cell: {share_sum.min():.3f} to {share_sum.max():.3f}. "
      f"Points with no map value: {fuel_nodata.mean():.2%}")

# ---------------------------------------------------------------------------
# 4. Fixed cell traits: housing
# ---------------------------------------------------------------------------
# Read the block table without the block outlines (not needed, and large).
blocks = pyogrio.read_dataframe(f"zip://{BLOCKS}", read_geometry=False,
                                columns=["INTPTLAT20", "INTPTLON20", "HOUSING20", "POP20"])
blocks["lat"], blocks["lon"] = blocks.INTPTLAT20.astype(float), blocks.INTPTLON20.astype(float)
print(f"Census blocks read: {len(blocks):,}. Housing units: {blocks.HOUSING20.sum():,}. Population: {blocks.POP20.sum():,}")

# gridMET rows run north to south and columns west to east, in equal steps.
# So the row and column of any position follow from one corner cell.
corner = grid.iloc[0]
blocks["iy"] = np.rint(corner.iy + (corner.lat - blocks.lat) / res).astype(int)
blocks["ix"] = np.rint(corner.ix + (blocks.lon - corner.lon) / res).astype(int)
check = grid.sample(1000, random_state=0)   # confirm the formula on 1,000 grid cells
assert (np.rint(corner.iy + (corner.lat - check.lat) / res) == check.iy).all() \
    and (np.rint(corner.ix + (check.lon - corner.lon) / res) == check.ix).all(), "row / column formula is wrong"
blocks["cell_id"] = blocks.iy * N_GRID_COLUMNS + blocks.ix
per_cell = blocks.groupby("cell_id")[["HOUSING20", "POP20"]].sum()
state = grid[["cell_id", "x_m", "y_m"]].copy()
state["housing_units"] = state.cell_id.map(per_cell.HOUSING20).fillna(0)
state["population"] = state.cell_id.map(per_cell.POP20).fillna(0)
print(f"    housing units placed in a California grid cell: {state.housing_units.sum():,.0f} "
      f"({state.housing_units.sum() / blocks.HOUSING20.sum():.2%} of all; the rest sit in border cells "
      "whose center is outside the state)")

# Housing within NEAR_KM: add up the cells whose centers are that close.
tree = cKDTree(state[["x_m", "y_m"]].values)
near = tree.query_ball_point(traits[["x_m", "y_m"]].values, r=NEAR_KM * 1000)
homes = state.housing_units.values
traits["housing_units"] = traits.cell_id.map(state.set_index("cell_id").housing_units).values
traits["population"] = traits.cell_id.map(state.set_index("cell_id").population).values
traits[f"housing_units_{NEAR_KM}km"] = [homes[idx].sum() for idx in near]
print(f"    study cells with no housing units: {(traits.housing_units == 0).sum():,} of {n_cells:,}. "
      f"Median homes within {NEAR_KM} km: {traits[f'housing_units_{NEAR_KM}km'].median():,.0f}")

# ---------------------------------------------------------------------------
# 5. Fixed cell traits: roads
# ---------------------------------------------------------------------------
roads = pd.read_parquet(ROADS, columns=["highway", "lons", "lats"])
print(f"Road pieces read: {len(roads):,}")
# One row per road point, with the road's class.
n_points = roads.lons.str.len().values
pts = pd.DataFrame({"lon": np.concatenate(roads.lons.values), "lat": np.concatenate(roads.lats.values),
                    "major": np.repeat(roads.highway.isin(MAJOR_ROADS).values, n_points),
                    "piece": np.repeat(np.arange(len(roads)), n_points)})
to_m = Transformer.from_crs(4326, 3310, always_xy=True)       # to California meters
pts["x_m"], pts["y_m"] = to_m.transform(pts.lon.values, pts.lat.values)
centers = traits[["x_m", "y_m"]].values
traits["road_dist_km"] = cKDTree(pts[["x_m", "y_m"]].values).query(centers)[0] / 1000
traits["major_road_dist_km"] = cKDTree(pts.loc[pts.major, ["x_m", "y_m"]].values).query(centers)[0] / 1000

# Road length in each cell. Each short stretch between two neighboring points
# of a road goes to the cell that holds the stretch's midpoint.
same_piece = pts.piece.values[1:] == pts.piece.values[:-1]
seg_km = np.hypot(np.diff(pts.x_m.values), np.diff(pts.y_m.values))[same_piece] / 1000
mid_lon = ((pts.lon.values[1:] + pts.lon.values[:-1]) / 2)[same_piece]
mid_lat = ((pts.lat.values[1:] + pts.lat.values[:-1]) / 2)[same_piece]
seg_cell = (np.rint(corner.iy + (corner.lat - mid_lat) / res).astype(int) * N_GRID_COLUMNS
            + np.rint(corner.ix + (mid_lon - corner.lon) / res).astype(int))
road_km = pd.Series(seg_km).groupby(seg_cell).sum()
traits["road_km"] = traits.cell_id.map(road_km).fillna(0).values
print(f"    distance to the nearest road: median {traits.road_dist_km.median():.2f} km, max {traits.road_dist_km.max():.2f} km. "
      f"Cells with no road: {(traits.road_km == 0).sum():,}. Longest stretch between two road points: {seg_km.max():.1f} km")

# ---------------------------------------------------------------------------
# 5b. Fixed cell traits: outdoor recreation places (step 07b)
# ---------------------------------------------------------------------------
places = pd.read_parquet(RECREATION)
places["x_m"], places["y_m"] = to_m.transform(places.lon.values, places.lat.values)
print(f"Recreation places read: {len(places):,}. By category: {places.category.value_counts().to_dict()}")
for category, column in RECREATION_COUNTS.items():
    these = places[places.category == category]
    if these.empty:
        traits[column] = 0
        continue
    tree_c = cKDTree(these[["x_m", "y_m"]].values)
    traits[column] = [len(i) for i in tree_c.query_ball_point(centers, r=NEAR_KM * 1000)]
camps = places[places.category == "camp_site"]
traits["camp_site_dist_km"] = cKDTree(camps[["x_m", "y_m"]].values).query(centers)[0] / 1000
print("    per study cell, median / max: " + ", ".join(
    f"{c} {traits[c].median():.0f} / {traits[c].max():.0f}" for c in RECREATION_COUNTS.values())
      + f". Distance to the nearest campground: median {traits.camp_site_dist_km.median():.1f} km")

trait_columns = [c for c in traits.columns if c not in ("cell_id", "unit_code", "lat", "lon", "x_m", "y_m")]
traits.to_parquet(PROCESSED / f"cell_traits_{REGION}.parquet", index=False)
print(f"Wrote data/processed/cell_traits_{REGION}.parquet: {len(traits):,} rows")

# ---------------------------------------------------------------------------
# 5c. Past fire rate per cell, from EARLIER YEARS ONLY (method choice 11)
# ---------------------------------------------------------------------------
# Every recorded wildfire in California from RECORD_FIRST_YEAR on, discovered
# in June to September. The past rate is a fact a duty chief knows before the
# season starts, so it may enter the forecast, as long as it never includes
# the row's own year or any later year.
con = sqlite3.connect(f"file:{FPA_SQLITE}?mode=ro", uri=True)        # mode=ro: open read-only
history = pd.read_sql("select FIRE_YEAR, DISCOVERY_DOY, LATITUDE, LONGITUDE from Fires where STATE = 'CA'", con)
con.close()
history["date"] = pd.to_datetime(history.FIRE_YEAR.astype(str) + "-01-01") + pd.to_timedelta(history.DISCOVERY_DOY - 1, unit="D")
history = history[history.date.dt.month.between(6, 9)]
assert history.FIRE_YEAR.between(RECORD_FIRST_YEAR, RECORD_LAST_YEAR).all(), "the record covers other years than expected"
history["x_m"], history["y_m"] = to_m.transform(history.LONGITUDE.values, history.LATITUDE.values)
history["cell_id"] = (np.rint(corner.iy + (corner.lat - history.LATITUDE) / res).astype(int) * N_GRID_COLUMNS
                      + np.rint(corner.ix + (history.LONGITUDE - corner.lon) / res).astype(int))
record_years = range(RECORD_FIRST_YEAR, RECORD_LAST_YEAR + 1)

# Fires per cell and per season: in the cell, and within NEAR_KM of its center.
in_cell = (history[history.cell_id.isin(cells.cell_id)].groupby(["cell_id", "FIRE_YEAR"]).size()
           .unstack(fill_value=0).reindex(index=traits.cell_id, columns=record_years, fill_value=0))
near_counts = {}
for y in record_years:
    these = history[history.FIRE_YEAR == y]
    near_counts[y] = [len(i) for i in cKDTree(these[["x_m", "y_m"]].values).query_ball_point(centers, r=NEAR_KM * 1000)]
near_cell = pd.DataFrame(near_counts, index=traits.cell_id)

# The window for a row of year Y: the PAST_YEARS record seasons before Y. The
# record ends in RECORD_LAST_YEAR, so rows after it use its last seasons.
past = []
for y in YEARS:
    window = [w for w in range(min(y, RECORD_LAST_YEAR + 1) - PAST_YEARS, min(y, RECORD_LAST_YEAR + 1))]
    assert max(window) < y and min(window) >= RECORD_FIRST_YEAR, f"year {y}: the window leaks or runs off the record"
    past.append(pd.DataFrame({"cell_id": traits.cell_id.values, "year": y,
                              "past_fires_cell": in_cell[window].mean(axis=1).values,
                              f"past_fires_{NEAR_KM}km": near_cell[window].mean(axis=1).values}))
past = pd.concat(past, ignore_index=True)
past["year"] = past.year.astype("int16")
print(f"Past fire rate: {len(history):,} recorded summer wildfires in California, {RECORD_FIRST_YEAR} to {RECORD_LAST_YEAR}. "
      f"Window: the {PAST_YEARS} seasons before each year. Fires per season, median / max per study cell: "
      f"in the cell {past.past_fires_cell.median():.2f} / {past.past_fires_cell.max():.2f}, within {NEAR_KM} km "
      f"{past[f'past_fires_{NEAR_KM}km'].median():.2f} / {past[f'past_fires_{NEAR_KM}km'].max():.2f}")

# ---------------------------------------------------------------------------
# 6. Labels
# ---------------------------------------------------------------------------
events = pd.read_parquet(PROCESSED / "ignition_labels.parquet")
main = events[events.is_main_label & events.cell_id.isin(cells.cell_id)].copy()
main["date"] = pd.to_datetime(main.ignition_date)
outside = ~main.date.dt.year.isin(YEARS)       # statewide stops in 2020 (method choice 12)
if outside.any():
    print(f"Satellite label events in years outside the table (left out): {outside.sum():,}")
    main = main[~outside]
main["two_plus"] = main.n_detections >= 2
per_day = main.groupby(["cell_id", "date"]).agg(n_events=("event_id", "size"), label_2plus=("two_plus", "max")).reset_index()
print(f"Main label events in the study cells: {len(main):,}, on {len(per_day):,} cell-days "
      f"({(per_day.n_events > 1).sum()} cell-days hold more than one event)")

# Recorded wildfires. Step 05 already placed each record in its grid cell and
# set its discovery date. Only fires in the study cells and in the season
# (the days of the table) are used.
fires = pd.read_parquet(INTERIM / "fpa_fod_ca_matched.parquet", columns=["FOD_ID", "discovery", "cell_id", "FIRE_SIZE"])
fires["date"] = pd.to_datetime(fires.discovery).dt.normalize()
in_study = fires.cell_id.isin(cells.cell_id) & fires.date.isin(pd.DatetimeIndex(all_dates))
fires = fires[in_study]
assert fires.date.dt.year.max() <= RECORD_LAST_YEAR
fires["ten_acres"] = fires.FIRE_SIZE >= 10
recorded = fires.groupby(["cell_id", "date"]).agg(rec_n_events=("FOD_ID", "size"),
                                                  rec_n_events_10ac=("ten_acres", "sum")).reset_index()
print(f"Recorded wildfires in the study cells and season: {len(fires):,}, on {len(recorded):,} cell-days. "
      f"Of 10 acres or more: {int(fires.ten_acres.sum()):,}")

# ---------------------------------------------------------------------------
# 7. Join everything and save
# ---------------------------------------------------------------------------
n_before = len(table)
# The rows run date by date, and within a date cell by cell in the order of
# `cells`. So the row of (date d, cell c) is d * n_cells + c, and each join
# below is a direct lookup by that position. Merging tables would copy the
# whole table, which statewide needs more memory than the laptop has
# (method choice 12). 64-bit decimals are stored as 32-bit, as before.
n_dates = len(all_dates)
assert (traits.cell_id.values == cells.cell_id.values).all(), "traits are not in the order of the cells"
assert (table.cell_id.values[:n_cells] == cells.cell_id.values).all() and \
    (table.date.values[::n_cells] == all_dates).all(), "the table's rows are not in date-then-cell order"
cell_pos = np.tile(np.arange(n_cells), n_dates)                  # the cell of each row, as a position in `cells`
date_index, cell_index = pd.DatetimeIndex(all_dates), pd.Index(cells.cell_id.values)


def row_of(cell_ids, dates):
    """The table row of each (cell, date) pair. Stops if a pair has no row."""
    rows = date_index.get_indexer(pd.DatetimeIndex(dates)) * n_cells + cell_index.get_indexer(cell_ids)
    assert (date_index.get_indexer(pd.DatetimeIndex(dates)) >= 0).all() and (cell_index.get_indexer(cell_ids) >= 0).all(), \
        "a (cell, date) pair has no row in the table"
    return rows


for c in trait_columns:
    values = traits[c].values
    table[c] = (values.astype("float32") if values.dtype == "float64" else values)[cell_pos]
# Holiday x place columns (method choice 9). Zero on every normal day.
# They use the 64-bit trait values, as before, and are then stored as 32-bit.
table["holiday_any"] = ((table.july4_window == 1) | (table.labor_day_weekend == 1)).astype("int8")
table["holiday_x_camp_sites"] = (table.holiday_any.values * np.log1p(traits.camp_sites_10km.values)[cell_pos]).astype("float32")
table["holiday_x_trailheads"] = (table.holiday_any.values * np.log1p(traits.trailheads_10km.values)[cell_pos]).astype("float32")
table["july4_x_population"] = (table.july4_window.values * np.log1p(traits.population.values)[cell_pos]).astype("float32")
# Past fire rate: `past` runs year by year, and within a year in the order of `cells`.
assert (past.cell_id.values == np.tile(cells.cell_id.values, len(YEARS))).all(), "past fire rows are out of order"
year_pos = np.repeat(pd.DatetimeIndex(all_dates).year.values - YEARS[0], n_cells)
for c in ("past_fires_cell", f"past_fires_{NEAR_KM}km"):
    table[c] = past[c].values[year_pos * n_cells + cell_pos].astype("float32")
assert table.past_fires_cell.notna().all(), "a row has no past fire rate"
# Satellite label events.
rows = row_of(per_day.cell_id.values, per_day.date.values)
for c, values in (("n_events", per_day.n_events.values), ("label_2plus", per_day.label_2plus.values)):
    column = np.zeros(n_before, "int8")
    column[rows] = values.astype("int8")
    table[c] = column
table["label"] = (table.n_events > 0).astype("int8")
assert len(table) == n_before, "a join changed the number of rows"
assert table.n_events.sum() == len(main), "some label events did not land on a row"

# Recorded wildfires.
rows = row_of(recorded.cell_id.values, recorded.date.values)
known = table.year <= RECORD_LAST_YEAR
for c in ("rec_n_events", "rec_n_events_10ac"):
    # Zero where the record exists and holds no fire. Empty after the record ends.
    column = np.zeros(n_before, "int16")
    column[rows] = recorded[c].values
    table[c] = pd.arrays.IntegerArray(column, mask=~known.values)
assert len(table) == n_before, "a join changed the number of rows"
table["rec_label"] = (table.rec_n_events > 0).astype("Int8")
assert int(table.rec_n_events.sum()) == len(fires), "some recorded wildfires did not land on a row"
for c in table.select_dtypes("float64").columns:
    table[c] = table[c].astype("float32")              # halves the file size, loses nothing that matters

out = PROCESSED / f"features_{REGION}.parquet"
table.to_parquet(out, index=False)
print(f"\nWrote {out.relative_to(ROOT)}: {len(table):,} rows, {table.shape[1]} columns, {out.stat().st_size / 1e6:.0f} MB")
print(f"Rows with label = 1: {table.label.sum():,} ({table.label.mean():.4%} of rows, 1 in {len(table) / table.label.sum():,.0f}). "
      f"With 2 or more detections: {table.label_2plus.sum():,}")
print("Label rows by year:", table.groupby("year").label.sum().to_dict())
print(f"Rows with a recorded wildfire (rec_label = 1): {int(table.rec_label.sum()):,} of {int(known.sum()):,} rows "
      f"with a record ({table.rec_label.mean():.4%}). Empty after {RECORD_LAST_YEAR}: {int((~known).sum()):,} rows")
print("Recorded-wildfire rows by year:", table[known].groupby("year").rec_label.sum().astype(int).to_dict())

# ---------------------------------------------------------------------------
# 8. Check tables
# ---------------------------------------------------------------------------
# One column at a time, so the table is never copied whole (method choice 12).
numeric_columns = [c for c in table.columns if c not in ("cell_id", "date", "unit_code")]
summary = pd.DataFrame([{"missing": table[c].isna().sum(), "min": table[c].min(), "mean": table[c].mean(),
                         "median": table[c].median(), "max": table[c].max()} for c in numeric_columns],
                       index=numeric_columns).round(3)
TABLES.mkdir(parents=True, exist_ok=True)
summary.to_csv(TABLES / f"features_summary_{REGION}.csv")
print(f"\nColumn summary (wrote outputs/tables/features_summary_{REGION}.csv):")
print(summary.to_string())
unexpected = summary.missing.drop(["rec_n_events", "rec_n_events_10ac", "rec_label"])
if unexpected.sum() > 0:
    print("NOTE: some feature values are missing. The model step must handle them.")

# A plain comparison, not a model: is the prior-day weather different on days
# with a fire? If a label carried no fire signal, its two columns would be
# about equal. Each label is compared on the rows where it is known.
weather_columns = [c for c in table.columns if c.endswith("_prev") or c.endswith("d") and "_mean" in c]
check_columns = weather_columns + ["days_since_rain", "past_fires_cell", f"past_fires_{NEAR_KM}km",
                                   "housing_units", "road_dist_km", "road_km"]
checked = table[check_columns]
std = checked.std()
compare = pd.DataFrame(index=check_columns)
for name, column in (("satellite", "label"), ("recorded", "rec_label")):
    is_known = table[column].notna().values
    fire = (table[column].fillna(0).astype(int) == 1).values
    compare[f"{name}_mean_on_other_days"] = checked[is_known & ~fire].mean()
    compare[f"{name}_mean_on_fire_days"] = checked[is_known & fire].mean()
    compare[f"{name}_difference_in_std"] = (compare[f"{name}_mean_on_fire_days"]
                                            - compare[f"{name}_mean_on_other_days"]) / std
compare.round(3).to_csv(TABLES / f"features_label_check_{REGION}.csv")
print(f"\nLabel days against other days (wrote outputs/tables/features_label_check_{REGION}.csv):")
print(compare.round(3).to_string())
