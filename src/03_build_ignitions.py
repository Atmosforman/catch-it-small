"""Step 03: turn satellite fire detections into fire events and ignitions.

WHAT THIS SCRIPT DOES
    A satellite does not report "fires". It reports hot pixels: one row per
    375 m pixel per overpass. One fire produces many rows over many days.
    This script groups the rows into fire events and takes the first detection
    of each event as its ignition. The ignitions become the labels that the
    forecasting model learns from.

    There is NO predictive model in this step. Nothing is trained. Every rule
    is fixed and listed under "Settings" below, so a reviewer can question it.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/03_build_ignitions.py

INPUTS
    data/raw/firms/viirs-snpp_<year>_United_States.csv   (step 01), 2012-2025
    data/processed/grid.parquet                          (step 02)

OUTPUTS
    data/interim/firms_ca_detections.parquet   every California detection, with
                                               the reason it was kept or dropped
                                               and its event number
    data/processed/ignitions.parquet           one row per fire event
    outputs/tables/ignitions_by_year.csv       counts per year, for the report
    outputs/tables/filter_counts.csv           rows in and out of each rule
    outputs/tables/cluster_sensitivity.csv     event counts under other settings

THE STEPS
    1. Keep detections whose pixel center is in a California grid cell.
    2. Drop low-confidence detections.
    3. Drop detections that FIRMS itself marks as a static source or offshore.
    4. Drop "persistent" locations: places that are hot in many separate years.
       Wildfire rarely returns to the same 500 m spot in 4 different years.
       Refineries, power plants, landfills and yearly field burns do.
    5. Cluster the remaining detections in space and time into fire events.
    6. Describe each event. Its first detection is the ignition.

WHAT THE LABEL MEANS (important for the report, section 3)
    A satellite sees a fire only if it is still burning at an overpass, large
    and hot enough, and not hidden by cloud or smoke. S-NPP passes about twice
    a day (about 1:30 pm and 1:30 am local time). So these events are fires
    that survived long enough to be seen. They are NOT all ignitions. Step 04
    measures how many real fires are caught, by fire size.

KNOWN LIMITS OF THIS STEP
    - Timing: the first detection can be up to about 12 hours after the true
      start. A fire first seen at 1:30 am probably started the day before.
      The column first_daynight records this so later steps can adjust.
    - Cropland and prescribed burns are not removed here. Step 05 flags
      cropland from the LANDFIRE fuel map.
    - Two fires that start close together in space and time become one event.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ---------------------------------------------------------------------------
# Settings (every rule in this step is one of these numbers)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "firms"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

YEARS = range(2012, 2026)            # 2012 through 2025

# Rule 4: persistent heat sources.
PERSIST_BIN_M = 500                  # size of the squares used to compare locations
PERSIST_MIN_YEARS = 4                # hot in this many separate years = persistent

# Rule 5: clustering. Two detections belong to the same fire event if they are
# at most CLUSTER_BINS squares apart (east-west and north-south) and at most
# CLUSTER_DAYS days apart. Links chain: A-B and B-C puts A, B and C together.
CLUSTER_BIN_M = 1000                 # square size for clustering: 1 km
CLUSTER_BINS = 2                     # up to 2 squares apart, so about 2 km (always under 3 km)
CLUSTER_DAYS = 5                     # up to 5 days apart

# Other settings to report next to the main one, as a sensitivity check.
SENSITIVITY = [(1, 3), (2, 3), (2, 5), (2, 10), (3, 5), (3, 10)]   # (bins, days)

# The fire season the project models: June through November.
SEASON_MONTHS = range(6, 12)

LOCAL_TZ = "America/Los_Angeles"     # used to turn UTC times into local dates

filter_log = []                      # collects (step, rows in, rows out) for the report


def note(step, rows_in, rows_out):
    """Print and remember how many rows a rule kept."""
    filter_log.append({"step": step, "rows_in": rows_in, "rows_out": rows_out,
                       "rows_dropped": rows_in - rows_out})
    print(f"{step:<58s} in {rows_in:>10,}   out {rows_out:>10,}   dropped {rows_in - rows_out:>10,}")


# ---------------------------------------------------------------------------
# 1. Read the detections and keep those in a California grid cell
# ---------------------------------------------------------------------------
grid = pd.read_parquet(PROCESSED / "grid.parquet")

# Work out how a latitude / longitude maps to a grid row (iy) and column (ix).
# The grid is regular: each step in iy or ix moves 1/24 of a degree.
# gridMET stores rows from north to south, so latitude falls as iy rises.
RES = 1 / 24
N_COLS = 1386                                    # columns in the full US weather grid
lat_of_row0 = (grid.lat + grid.iy * RES).median()    # latitude of row 0
lon_of_col0 = (grid.lon - grid.ix * RES).median()    # longitude of column 0
# Safety check: the formula must reproduce the grid's own positions.
assert np.allclose(lat_of_row0 - grid.iy * RES, grid.lat, atol=1e-4), "row formula is wrong"
assert np.allclose(lon_of_col0 + grid.ix * RES, grid.lon, atol=1e-4), "column formula is wrong"
california_cells = set(grid.cell_id)

# A rough box around California. It only speeds up reading. The exact test is
# the grid-cell lookup below.
BOX = dict(west=grid.lon.min() - 0.1, east=grid.lon.max() + 0.1,
           south=grid.lat.min() - 0.1, north=grid.lat.max() + 0.1)

parts, us_rows = [], 0
for year in YEARS:
    d = pd.read_csv(RAW / f"viirs-snpp_{year}_United_States.csv",
                    dtype={"acq_time": str, "confidence": str, "satellite": str, "version": str})
    us_rows += len(d)
    # Guard for must-fix 2: the labels must come from S-NPP only ("N").
    assert set(d.satellite.unique()) == {"N"}, f"{year}: found a satellite other than S-NPP"
    d = d[d.longitude.between(BOX["west"], BOX["east"]) & d.latitude.between(BOX["south"], BOX["north"])]
    parts.append(d)
det = pd.concat(parts, ignore_index=True)
note("Read US files, keep the box around California", us_rows, len(det))

# Find the grid cell of each detection (nearest cell center).
iy = np.rint((lat_of_row0 - det.latitude) / RES).astype(int)
ix = np.rint((det.longitude - lon_of_col0) / RES).astype(int)
det["cell_id"] = iy * N_COLS + ix
n = len(det)
det = det[det.cell_id.isin(california_cells)].reset_index(drop=True)
note("Keep detections in a California grid cell", n, len(det))

# Time: build the UTC timestamp, then the local date and year.
det["time_utc"] = pd.to_datetime(det.acq_date + " " + det.acq_time.str.zfill(4), format="%Y-%m-%d %H%M", utc=True)
local = det.time_utc.dt.tz_convert(LOCAL_TZ)
det["local_date"] = local.dt.tz_localize(None).dt.normalize()
det["year"] = det.local_date.dt.year
# Day number since a fixed start. Clustering needs "days apart" as a plain number.
det["day_num"] = (det.local_date - pd.Timestamp("2012-01-01")).dt.days

# Position in meters (California Albers), so distances are true distances.
to_meters = Transformer.from_crs(4326, 3310, always_xy=True)
det["x_m"], det["y_m"] = to_meters.transform(det.longitude.values, det.latitude.values)

# ---------------------------------------------------------------------------
# 2-4. Apply the filter rules. Each detection gets a "status" that says why it
#      was kept or dropped. Nothing is deleted from the saved detection file.
# ---------------------------------------------------------------------------
det["status"] = "kept"

# Rule 2: FIRMS confidence is l (low), n (nominal) or h (high). Low-confidence
# detections are often sun glint or hot bare ground.
low = det.confidence.eq("l")
det.loc[low, "status"] = "low_confidence"
note("Rule 2: drop low-confidence detections", len(det), int((det.status == "kept").sum()))

# Rule 3: FIRMS type 0 = presumed vegetation fire, 1 = volcano,
# 2 = other static land source, 3 = offshore. Keep type 0 only.
n = int((det.status == "kept").sum())
det.loc[(det.status == "kept") & det["type"].ne(0), "status"] = "firms_static_or_offshore"
note("Rule 3: drop FIRMS static-source and offshore types", n, int((det.status == "kept").sum()))

# Rule 4: persistent locations. Put each remaining detection in a 500 m square
# and count in how many different years that square was hot.
det["pbin"] = (np.floor(det.x_m / PERSIST_BIN_M).astype(np.int64) * 10_000_000
               + np.floor(det.y_m / PERSIST_BIN_M).astype(np.int64))
kept = det[det.status == "kept"]
years_hot = kept.groupby("pbin").year.nunique()
for threshold in (3, 4, 5, 6):   # printed so the reader sees how sensitive the rule is
    squares = years_hot[years_hot >= threshold].index
    print(f"    squares hot in {threshold}+ separate years: {len(squares):,} squares, "
          f"{int(kept.pbin.isin(squares).sum()):,} detections")
persistent = years_hot[years_hot >= PERSIST_MIN_YEARS].index
n = len(kept)
det.loc[(det.status == "kept") & det.pbin.isin(persistent), "status"] = "persistent_location"
note(f"Rule 4: drop squares hot in {PERSIST_MIN_YEARS}+ separate years", n, int((det.status == "kept").sum()))


# ---------------------------------------------------------------------------
# 5. Cluster the kept detections into fire events
# ---------------------------------------------------------------------------
def cluster(x_m, y_m, day_num, max_bins, max_days):
    """Group detections into events. Returns one event number per detection.

    Method, in plain words:
      a. Put every detection in a box: a 1 km square on one day. Many
         detections share a box, so there are far fewer boxes than detections.
      b. Two boxes are "linked" if they are at most max_bins squares apart in
         each direction and at most max_days days apart.
      c. An event is a set of boxes joined by links, directly or through a
         chain of other boxes. (In graph terms: a connected component.)

    This gives the same answer every time. It needs no starting guess and no
    target number of events.
    """
    bx = np.floor(x_m / CLUSTER_BIN_M).astype(np.int64)
    by = np.floor(y_m / CLUSTER_BIN_M).astype(np.int64)
    t = np.asarray(day_num, dtype=np.int64)

    # Give every box one whole-number code. The padding leaves empty space at
    # the edges, so adding an offset can never wrap around into a real box.
    pad = max(max_bins, max_days) + 1
    bx, by, t = bx - bx.min() + pad, by - by.min() + pad, t - t.min() + pad
    size_y, size_t = by.max() + pad + 1, t.max() + pad + 1
    code = (bx * size_y + by) * size_t + t

    boxes, box_of_detection = np.unique(code, return_inverse=True)   # boxes are sorted

    # For each possible offset, find the boxes that have a neighbor at that
    # offset. Offsets only look forward in time (dt >= 0): a link from A to B
    # is the same link as from B to A, so one direction is enough.
    link_from, link_to = [], []
    for dx in range(-max_bins, max_bins + 1):
        for dy in range(-max_bins, max_bins + 1):
            for dt in range(0, max_days + 1):
                if dx == 0 and dy == 0 and dt == 0:
                    continue
                neighbor_code = boxes + (dx * size_y + dy) * size_t + dt
                pos = np.searchsorted(boxes, neighbor_code)
                pos[pos == len(boxes)] = 0
                found = boxes[pos] == neighbor_code
                link_from.append(np.flatnonzero(found).astype(np.int32))
                link_to.append(pos[found].astype(np.int32))
    link_from, link_to = np.concatenate(link_from), np.concatenate(link_to)

    graph = coo_matrix((np.ones(len(link_from), dtype=bool), (link_from, link_to)),
                       shape=(len(boxes), len(boxes)))
    n_events, event_of_box = connected_components(graph, directed=False)
    return event_of_box[box_of_detection], n_events, len(boxes)


kept = det[det.status == "kept"]
event, n_events, n_boxes = cluster(kept.x_m.values, kept.y_m.values, kept.day_num.values,
                                   CLUSTER_BINS, CLUSTER_DAYS)
det["event_id"] = -1                           # -1 = not in any event (dropped detections)
det.loc[kept.index, "event_id"] = event
print(f"\nClustering ({CLUSTER_BINS} squares, {CLUSTER_DAYS} days): {len(kept):,} detections "
      f"-> {n_boxes:,} boxes -> {n_events:,} fire events")

# ---------------------------------------------------------------------------
# 6. Describe each event. The first detection is the ignition.
# ---------------------------------------------------------------------------
kept = det[det.status == "kept"].copy()

# The first overpass of an event: all its detections within 15 minutes of its
# earliest one. One overpass takes a few minutes to cross California.
first_time = kept.groupby("event_id").time_utc.transform("min")
first_pass = kept[kept.time_utc <= first_time + pd.Timedelta(minutes=15)].copy()

# The ignition point: the first-overpass detection closest to the middle of
# the first-overpass detections. Using a real detection (not the average
# position) guarantees the point lies on a pixel that actually burned.
first_pass["cx"] = first_pass.groupby("event_id").x_m.transform("mean")
first_pass["cy"] = first_pass.groupby("event_id").y_m.transform("mean")
first_pass["dist_to_middle"] = np.hypot(first_pass.x_m - first_pass.cx, first_pass.y_m - first_pass.cy)
ignition_rows = first_pass.loc[first_pass.groupby("event_id").dist_to_middle.idxmin()]

ignitions = ignition_rows[["event_id", "cell_id", "local_date", "time_utc", "latitude", "longitude",
                           "x_m", "y_m", "daynight"]].rename(columns={
                               "local_date": "ignition_date", "time_utc": "first_time_utc",
                               "daynight": "first_daynight"}).set_index("event_id")

# Size measures for the whole event.
kept["box1km"] = (np.floor(kept.x_m / CLUSTER_BIN_M).astype(np.int64) * 10_000_000
                  + np.floor(kept.y_m / CLUSTER_BIN_M).astype(np.int64))
by_event = kept.groupby("event_id")
ignitions["n_detections"] = by_event.size()                         # hot pixels in total
ignitions["n_first_pass"] = first_pass.groupby("event_id").size()   # hot pixels at first sight
ignitions["n_days_detected"] = by_event.day_num.nunique()           # days with a detection
ignitions["last_date"] = by_event.local_date.max()
ignitions["area_km2_approx"] = by_event.box1km.nunique()            # 1 km squares touched
ignitions["max_frp_mw"] = by_event.frp.max()                        # peak fire radiative power
ignitions["any_high_confidence"] = by_event.confidence.agg(lambda s: bool((s == "h").any()))
ignitions = ignitions.reset_index()

ignitions["year"] = ignitions.ignition_date.dt.year
ignitions["in_season"] = ignitions.ignition_date.dt.month.isin(SEASON_MONTHS)
ignitions = ignitions.merge(grid[["cell_id", "main_jurisdiction", "sra_frac"]], on="cell_id", how="left")
ignitions = ignitions.sort_values(["first_time_utc", "event_id"]).reset_index(drop=True)

# ---------------------------------------------------------------------------
# 7. Save, and print the tables for the report
# ---------------------------------------------------------------------------
INTERIM.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)
det.drop(columns=["pbin"]).to_parquet(INTERIM / "firms_ca_detections.parquet", index=False)
ignitions.to_parquet(PROCESSED / "ignitions.parquet", index=False)
pd.DataFrame(filter_log).to_csv(TABLES / "filter_counts.csv", index=False)
print(f"\nWrote data/interim/firms_ca_detections.parquet: {len(det):,} rows")
print(f"Wrote data/processed/ignitions.parquet: {len(ignitions):,} rows (one per fire event)")
print("\nDetections by final status:")
print(det.status.value_counts().to_string())

by_year = ignitions.groupby("year").agg(
    events=("event_id", "size"),
    in_season=("in_season", "sum"),
    single_detection=("n_detections", lambda s: int((s == 1).sum())),
    events_5plus_detections=("n_detections", lambda s: int((s >= 5).sum())),
    in_season_sra_majority=("sra_frac", lambda s: int(((s > 0.5) & ignitions.loc[s.index, "in_season"]).sum())),
    detections=("n_detections", "sum"),
)
by_year.loc["total"] = by_year.sum()
by_year.to_csv(TABLES / "ignitions_by_year.csv")
print("\nFire events by year (in_season = June to November):")
print(by_year.to_string())

print("\nEvent size (number of detections):")
size_bins = pd.cut(ignitions.n_detections, [0, 1, 2, 4, 9, 49, 499, 10**9],
                   labels=["1", "2", "3-4", "5-9", "10-49", "50-499", "500+"])
print(size_bins.value_counts().sort_index().to_string())
print("\nFirst seen on a day or night overpass:", ignitions.first_daynight.value_counts().to_dict())

# Sensitivity: how does the number of events change with other settings?
print("\nSensitivity of the event count to the clustering settings:")
rows = []
for bins, days in SENSITIVITY:
    _, n_ev, _ = cluster(kept.x_m.values, kept.y_m.values, kept.day_num.values, bins, days)
    rows.append({"squares_apart": bins, "days_apart": days, "events": n_ev,
                 "main_setting": (bins, days) == (CLUSTER_BINS, CLUSTER_DAYS)})
sensitivity = pd.DataFrame(rows)
sensitivity["change_vs_main"] = (sensitivity.events / n_events - 1).map("{:+.1%}".format)
sensitivity.to_csv(TABLES / "cluster_sensitivity.csv", index=False)
print(sensitivity.to_string(index=False))
