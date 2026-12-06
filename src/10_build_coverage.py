"""Step 10: build the coverage data (who can reach which cell, and how fast).

WHAT THIS SCRIPT DOES
    The staging model needs to know which cells an engine can reach within the
    response time from each place it could wait. This script computes that.

      1. It builds a road network from the roads of step 07 and gives every
         road a travel speed by its class.
      2. It creates CANDIDATE STAGING SITES: places where a mobile engine could
         wait. They sit on a 10 km lattice, each moved to the nearest public road.
      3. It reads the existing FIRE STATIONS.
      4. It computes the drive time from every site and every station to every
         study cell: the fastest route over the road network.
      5. It marks FIXED COVERAGE: cells that a station already reaches in time.

    There is NO predictive model in this step. It is shortest-path arithmetic.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/10_build_coverage.py              pilot region
    .venv/bin/python -I src/10_build_coverage.py statewide    all of California (stage 3)

INPUTS
    data/interim/roads/roads_<region>.parquet     (step 07) drivable roads
    data/processed/cell_traits_<region>.parquet   (step 08) the study cells
    data/raw/calfire/facilities.geojson           (step 01) fire stations

OUTPUTS
    data/processed/sites_<region>.parquet         candidate staging sites
    data/processed/stations_<region>.parquet      fire stations used
    data/processed/drive_times_<region>.parquet   one row per (source, cell) pair within MAX_MINUTES
    data/processed/fixed_coverage_<region>.parquet   per cell: minutes to the nearest station
    outputs/tables/coverage_summary_<region>.csv  share of cells covered, by threshold and method
    outputs/figures/coverage_<region>.png         map: fixed coverage, stations, candidate sites

COLUMNS OF drive_times
    source_id       "site_<n>" or "station_<n>"
    source_type     "site" or "station"
    cell_id         the study cell
    road_minutes    fastest drive time over the road network (empty if no route within MAX_MINUTES)
    line_minutes    the fallback: straight-line distance x 1.4, at 35 mph

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. CANDIDATE SITES ARE SEPARATE FROM STATIONS. If engines could only be
       staged at stations, every cell near a staging place would already be
       covered, and staging would add nothing. (Handoff, must-fix 1.)
    2. Speeds come from the road class (SPEED_MPH below), not from posted
       limits. Only a minority of roads in the map carry a posted limit. The
       speeds are our assumption for an engine that responds to a call.
    3. One-way streets are respected. Roads marked "access = no" are dropped.
       Private roads are kept: an engine may use them in an emergency.
    4. A cell is represented by its center. The center is tied to the nearest
       road point, and the off-road stretch is driven at OFFROAD_MPH. Cells
       are 4 km wide, so "reached" means the engine reaches the cell's middle.
    5. Only the largest connected piece of the road network is used. Small
       pieces that connect to nothing (mapping gaps) would trap a route.
    6. FIXED COVERAGE counts every active fire station in the facilities file
       that is not volunteer-staffed: state stations, stations that CAL FIRE
       staffs for local government, local stations and contract-county
       stations. A "state only" version is saved as a sensitivity.
       ASSUMPTION, NOT YET CONFIRMED: the meaning of the station codes
       (FSA, FSB, FSAB, FSL, FSCC) is our reading of the file.
    7. The fallback (straight line x 1.4 at 35 mph) is computed for every pair
       and saved next to the road time, so later steps can use either.
    8. STATEWIDE (stage 3, 2026-11-24). The region is the first argument. To
       fit the 8 GB laptop, the road points are read straight into compact
       arrays, and routes are computed for 2 sources at a time instead of 8.
       Each source's routes are computed on their own, so neither change
       alters a result; the pilot rerun reproduced the earlier files exactly.

KNOWN LIMITS
    - No traffic, no road closures, no turn delays, no slope.
    - The road map is from 2026 and is used for all years.
    - Stations outside the region rectangle (step 07's margin) are not seen.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

REGION = sys.argv[1] if len(sys.argv) > 1 else "pilot"      # method choice 8
assert REGION in ("pilot", "statewide"), "region must be 'pilot' or 'statewide'"
MAX_MINUTES = 45                # drive times above this are not stored
THRESHOLDS = (15, 20, 30)        # response times reported. 20 minutes is the project's main value.
MAIN_THRESHOLD = 20
SITE_SPACING_KM = 10             # lattice spacing of candidate sites (method choice 1)
SITE_MAX_FROM_CELL_KM = 10       # a lattice point is kept if a study cell is this close
SITE_MAX_SNAP_KM = 3             # ... and a public road is this close
STATION_MAX_SNAP_KM = 1
OFFROAD_MPH = 10                 # speed between a road point and a cell center (method choice 4)
LINE_FACTOR, LINE_MPH = 1.4, 35  # the fallback (method choice 7)
KM_PER_MILE = 1.609344

# Travel speed by road class, in miles per hour (method choice 2).
SPEED_MPH = {"motorway": 65, "trunk": 55, "primary": 45, "secondary": 40, "tertiary": 35,
             "motorway_link": 35, "trunk_link": 35, "primary_link": 30, "secondary_link": 30, "tertiary_link": 30,
             "unclassified": 30, "residential": 25, "road": 25, "living_street": 15, "service": 15, "track": 15}
# A staging site must be on a public road an engine can park beside.
SITE_ROADS = {"trunk", "primary", "secondary", "tertiary", "unclassified", "residential"}
NO_SNAP_ROADS = {"motorway", "motorway_link", "trunk_link"}      # nothing is tied to a freeway or its ramps

STATION_TYPES = {"FSA": "local, staffed by CAL FIRE under contract", "FSB": "state (CAL FIRE)",
                 "FSAB": "combined state and contract", "FSL": "local government", "FSCC": "contract county"}
STATE_TYPES = {"FSB", "FSAB"}

# ---------------------------------------------------------------------------
# 1. Build the road network
# ---------------------------------------------------------------------------
# The point lists are read straight into compact arrays (method choice 8).
road_table = pq.read_table(ROOT / "data" / "interim" / "roads" / f"roads_{REGION}.parquet",
                           columns=["highway", "oneway", "access", "node_ids", "lons", "lats"])
roads = road_table.select(["highway", "oneway", "access"]).to_pandas()
print(f"Road pieces read: {len(roads):,}")
closed = (roads.access == "no").values
roads = roads[~closed].reset_index(drop=True)
road_table = road_table.filter(pa.array(~closed))
print(f"    dropped as closed to all traffic (access = no): {closed.sum():,}. Kept: {len(roads):,}")

# One row per road point.
n_points = pc.list_value_length(road_table["node_ids"]).to_numpy()
point_node = road_table["node_ids"].combine_chunks().flatten().to_numpy()
point_lon = road_table["lons"].combine_chunks().flatten().to_numpy()
point_lat = road_table["lats"].combine_chunks().flatten().to_numpy()
del road_table
point_piece = np.repeat(np.arange(len(roads)), n_points)
assert len(point_node) == len(point_lon) == len(point_piece), "road point lists do not line up"

# Give every distinct map point a number from 0 to N-1 (a "node" of the network).
node_ids, first_seen, point_index = np.unique(point_node, return_index=True, return_inverse=True)
n_nodes = len(node_ids)
to_m = Transformer.from_crs(4326, 3310, always_xy=True)          # to California meters
node_x, node_y = to_m.transform(point_lon[first_seen], point_lat[first_seen])
print(f"Road points: {len(point_node):,}. Distinct points (network nodes): {n_nodes:,}")
del point_node, point_lon, point_lat, first_seen, node_ids      # not needed again (method choice 8)
# Node numbers fit in 32 bits; that halves the largest arrays below (method choice 8).
assert n_nodes < 2 ** 31
point_index = point_index.astype(np.int32)

# Road-level facts, worked out once per road and then copied to its points or
# stretches (method choice 8). Looking them up per point would turn millions
# of road class names into separate pieces of text.
oneway_road = roads.oneway.fillna("").str.lower()
motorway_road = roads.highway.isin(["motorway", "motorway_link"]).values
forward_road = oneway_road.isin(["yes", "true", "1"]).values | (motorway_road & (oneway_road != "no").values)
backward_road = (oneway_road == "-1").values
site_road = roads.highway.isin(SITE_ROADS).values
no_snap_road = roads.highway.isin(NO_SNAP_ROADS).values

# One edge between each two neighboring points of a road piece.
same_piece = point_piece[1:] == point_piece[:-1]
a, b = point_index[:-1][same_piece], point_index[1:][same_piece]
piece = point_piece[:-1][same_piece]
length_km = np.hypot(node_x[a] - node_x[b], node_y[a] - node_y[b]) / 1000
speed_kmh = roads.highway.map(SPEED_MPH).values[piece] * KM_PER_MILE
assert not np.isnan(speed_kmh).any(), "a road class has no speed"
minutes = length_km / speed_kmh * 60

# Direction. Freeways are one-way unless the map says otherwise. "-1" means
# one-way against the order of the points.
forward_only, backward_only = forward_road[piece], backward_road[piece]
go_forward, go_backward = ~backward_only, ~forward_only | backward_only
u = np.concatenate([a[go_forward], b[go_backward]])
v = np.concatenate([b[go_forward], a[go_backward]])
t = np.concatenate([minutes[go_forward], minutes[go_backward]])
loops = u == v
u, v, t = u[~loops], v[~loops], t[~loops]
del a, b, piece, minutes, go_forward, go_backward, loops
# If two edges join the same two nodes, keep the faster one. (Building the
# matrix directly would ADD their times, which is wrong.)
order = np.lexsort((t, v, u))
u, v, t = u[order], v[order], t[order]
first = np.r_[True, (u[1:] != u[:-1]) | (v[1:] != v[:-1])]
u, v, t = u[first], v[first], np.maximum(t[first], 1e-6)      # a zero would read as "no edge"
del order, first
network = csr_matrix((t, (u, v)), shape=(n_nodes, n_nodes))
del u, v, t
print(f"Network edges (one per direction): {network.nnz:,}. Total road length: {length_km.sum():,.0f} km. "
      f"One-way stretches: {(forward_only | backward_only).sum():,}")

# Keep the largest connected piece (method choice 5).
n_parts, part = connected_components(network, directed=False)
main_part = np.bincount(part).argmax()
in_main = part == main_part
print(f"Connected pieces: {n_parts:,}. Nodes in the largest piece: {in_main.sum():,} ({in_main.mean():.1%})")

# The classes of road each node lies on, for the snapping rules.
node_on_site_road = np.zeros(n_nodes, bool)
node_on_site_road[point_index[site_road[point_piece]]] = True
node_no_snap = np.ones(n_nodes, bool)        # True if the node lies ONLY on freeway-type roads
node_no_snap[point_index[~no_snap_road[point_piece]]] = False
snap_any = np.flatnonzero(in_main & ~node_no_snap)
snap_site = np.flatnonzero(in_main & node_on_site_road)
tree_any = cKDTree(np.c_[node_x[snap_any], node_y[snap_any]])
tree_site = cKDTree(np.c_[node_x[snap_site], node_y[snap_site]])
del roads, point_piece, point_index

# ---------------------------------------------------------------------------
# 2. The study cells, tied to the network
# ---------------------------------------------------------------------------
cells = pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet")[["cell_id", "unit_code", "lat", "lon", "x_m", "y_m"]]
dist, idx = tree_any.query(cells[["x_m", "y_m"]].values)
cells["node"] = snap_any[idx]
cells["access_minutes"] = dist / 1000 / (OFFROAD_MPH * KM_PER_MILE) * 60
print(f"Study cells: {len(cells):,}. Off-road stretch to the cell center: median {np.median(dist) / 1000:.2f} km, "
      f"max {dist.max() / 1000:.2f} km (max {cells.access_minutes.max():.1f} minutes)")

# ---------------------------------------------------------------------------
# 3. Candidate staging sites
# ---------------------------------------------------------------------------
step = SITE_SPACING_KM * 1000
gx = np.arange(cells.x_m.min() - step, cells.x_m.max() + step + 1, step)
gy = np.arange(cells.y_m.min() - step, cells.y_m.max() + step + 1, step)
lattice = np.array([(x, y) for x in gx for y in gy])
near_cell = cKDTree(cells[["x_m", "y_m"]].values).query(lattice)[0] <= SITE_MAX_FROM_CELL_KM * 1000
dist, idx = tree_site.query(lattice)
keep = near_cell & (dist <= SITE_MAX_SNAP_KM * 1000)
print(f"Lattice points at {SITE_SPACING_KM} km spacing: {len(lattice):,}. Within {SITE_MAX_FROM_CELL_KM} km of a study cell: "
      f"{near_cell.sum():,}. Also within {SITE_MAX_SNAP_KM} km of a public road (kept): {keep.sum():,}")
sites = pd.DataFrame({"node": snap_site[idx[keep]], "moved_km": dist[keep] / 1000}).drop_duplicates("node").reset_index(drop=True)
sites["x_m"], sites["y_m"] = node_x[sites.node], node_y[sites.node]
to_deg = Transformer.from_crs(3310, 4326, always_xy=True)
sites["lon"], sites["lat"] = to_deg.transform(sites.x_m.values, sites.y_m.values)
sites.insert(0, "source_id", [f"site_{i}" for i in range(len(sites))])
print(f"Candidate staging sites: {len(sites):,}")

# ---------------------------------------------------------------------------
# 4. Fire stations
# ---------------------------------------------------------------------------
fac = gpd.read_file(ROOT / "data" / "raw" / "calfire" / "facilities.geojson").to_crs(3310)
print(f"Facilities read: {len(fac):,}")
is_station = fac.TYPE.isin(STATION_TYPES)
active = fac.FACILITY_STATUS == "Active"
volunteer = fac.STAFFING == "V"
print(f"    fire stations (types {', '.join(STATION_TYPES)}): {is_station.sum():,}. Active: {(is_station & active).sum():,}. "
      f"Active and not volunteer-staffed: {(is_station & active & ~volunteer).sum():,}")
stations = fac[is_station & active & ~volunteer & ~fac.geometry.is_empty].copy()
stations["x_m"], stations["y_m"] = stations.geometry.x, stations.geometry.y
# Keep stations inside the rectangle that the road extract covers.
inside = stations.x_m.between(node_x.min(), node_x.max()) & stations.y_m.between(node_y.min(), node_y.max())
stations = stations[inside]
dist, idx = tree_any.query(stations[["x_m", "y_m"]].values)
on_road = dist <= STATION_MAX_SNAP_KM * 1000
print(f"    inside the road rectangle: {inside.sum():,}. Within {STATION_MAX_SNAP_KM} km of a road (kept): {on_road.sum():,}")
stations = pd.DataFrame({"name": stations.NAME.values, "type": stations.TYPE.values, "unit": stations.UNIT.values,
                         "funding": stations.FUNDING.values, "staffing": stations.STAFFING.values,
                         "x_m": stations.x_m.values, "y_m": stations.y_m.values, "node": snap_any[idx],
                         "moved_km": dist / 1000})[on_road].reset_index(drop=True)
stations["state_station"] = stations.type.isin(STATE_TYPES)
stations["lon"], stations["lat"] = to_deg.transform(stations.x_m.values, stations.y_m.values)
stations.insert(0, "source_id", [f"station_{i}" for i in range(len(stations))])
print("    stations by type:", stations.type.value_counts().to_dict())

sites.to_parquet(PROCESSED / f"sites_{REGION}.parquet", index=False)
stations.to_parquet(PROCESSED / f"stations_{REGION}.parquet", index=False)

# ---------------------------------------------------------------------------
# 5. Drive times from every source to every cell
# ---------------------------------------------------------------------------
sources = pd.concat([sites.assign(source_type="site"), stations.assign(source_type="station")],
                    ignore_index=True)[["source_id", "source_type", "node", "x_m", "y_m"]]
cell_nodes, cell_access = cells.node.values, cells.access_minutes.values
cell_xy = cells[["x_m", "y_m"]].values
line_speed_m_per_min = LINE_MPH * KM_PER_MILE * 1000 / 60
print(f"\nComputing fastest routes from {len(sources):,} sources ({len(sites):,} sites, {len(stations):,} stations) ...")

parts = []
BATCH = 2        # sources per call. Each call returns one row of n_nodes numbers per source (method choice 8).
for start in range(0, len(sources), BATCH):
    batch = sources.iloc[start:start + BATCH]
    # Dijkstra's algorithm: the fastest time from each source to every node,
    # following edge directions. It stops exploring beyond MAX_MINUTES.
    reach = dijkstra(network, directed=True, indices=batch.node.values, limit=MAX_MINUTES)
    for row, src in zip(reach, batch.itertuples()):
        road = row[cell_nodes] + cell_access
        road[~np.isfinite(road) | (road > MAX_MINUTES)] = np.nan
        line = np.hypot(cell_xy[:, 0] - src.x_m, cell_xy[:, 1] - src.y_m) * LINE_FACTOR / line_speed_m_per_min
        keep = np.isfinite(road) | (line <= MAX_MINUTES)
        parts.append(pd.DataFrame({"source_id": src.source_id, "source_type": src.source_type,
                                   "cell_id": cells.cell_id.values[keep],
                                   "road_minutes": road[keep].astype("float32"),
                                   "line_minutes": line[keep].astype("float32")}))
    if (start // BATCH) % 20 == 0:
        print(f"    {min(start + BATCH, len(sources)):,} of {len(sources):,} sources done", flush=True)
times = pd.concat(parts, ignore_index=True)
times.to_parquet(PROCESSED / f"drive_times_{REGION}.parquet", index=False)
print(f"Wrote data/processed/drive_times_{REGION}.parquet: {len(times):,} (source, cell) pairs within {MAX_MINUTES} minutes "
      f"by either method. With a road route: {times.road_minutes.notna().sum():,}")

# Sanity check of the speeds: compare the two methods on pairs that have both.
both = times[times.road_minutes.notna() & (times.line_minutes > 5)]
ratio = both.road_minutes / both.line_minutes
print(f"Road time / fallback time on {len(both):,} pairs: median {ratio.median():.2f}, "
      f"middle 80 percent {ratio.quantile(0.1):.2f} to {ratio.quantile(0.9):.2f} "
      "(1.00 would mean the fallback matches the road network)")

# ---------------------------------------------------------------------------
# 6. Fixed coverage: minutes from each cell to its nearest station
# ---------------------------------------------------------------------------
st = times[times.source_type == "station"].merge(stations[["source_id", "state_station"]], on="source_id")
fixed = cells[["cell_id", "unit_code", "lat", "lon"]].copy()
for name, part_rows in (("all", st), ("state", st[st.state_station])):
    fixed[f"road_minutes_{name}"] = fixed.cell_id.map(part_rows.groupby("cell_id").road_minutes.min())
    fixed[f"line_minutes_{name}"] = fixed.cell_id.map(part_rows.groupby("cell_id").line_minutes.min())
fixed.to_parquet(PROCESSED / f"fixed_coverage_{REGION}.parquet", index=False)

rows = []
for th in THRESHOLDS:
    for name, label in (("all", "all staffed stations"), ("state", "state stations only")):
        rows.append({"threshold_minutes": th, "stations_counted": label,
                     "cells": len(fixed),
                     "covered_by_road_time": (fixed[f"road_minutes_{name}"] <= th).mean(),
                     "covered_by_fallback": (fixed[f"line_minutes_{name}"] <= th).mean()})
    site_cells = times[(times.source_type == "site") & (times.road_minutes <= th)]
    rows.append({"threshold_minutes": th, "stations_counted": "candidate sites (any site reaches the cell)",
                 "cells": len(fixed), "covered_by_road_time": site_cells.cell_id.nunique() / len(fixed),
                 "covered_by_fallback": times[(times.source_type == "site") & (times.line_minutes <= th)].cell_id.nunique() / len(fixed)})
summary = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
summary.to_csv(TABLES / f"coverage_summary_{REGION}.csv", index=False)
print(f"\nShare of the {len(fixed):,} study cells reached in time (wrote outputs/tables/coverage_summary_{REGION}.csv):")
print(summary.to_string(index=False, formatters={"covered_by_road_time": "{:.1%}".format, "covered_by_fallback": "{:.1%}".format}))

uncovered = fixed[~(fixed.road_minutes_all <= MAIN_THRESHOLD)]
reachable = uncovered.cell_id.isin(times[(times.source_type == "site") & (times.road_minutes <= MAIN_THRESHOLD)].cell_id)
per_site = times[(times.source_type == "site") & (times.road_minutes <= MAIN_THRESHOLD)].groupby("source_id").cell_id.nunique()
print(f"\nAt {MAIN_THRESHOLD} minutes: {len(uncovered):,} cells have no station in reach. "
      f"A candidate site can reach {reachable.sum():,} of them. This is the room that staging has to add coverage.")
print(f"Cells one site reaches in {MAIN_THRESHOLD} minutes: median {per_site.median():.0f}, max {per_site.max()}. "
      f"Sites that reach no cell: {len(sites) - len(per_site)}")
print("Uncovered cells by unit:", uncovered.unit_code.value_counts().to_dict())

# ---------------------------------------------------------------------------
# 7. Map
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 8.5))
covered = fixed.road_minutes_all <= MAIN_THRESHOLD
ax.scatter(fixed.lon[covered], fixed.lat[covered], s=9, c="#9ecae1", marker="s", linewidths=0,
           label=f"cell with a station within {MAIN_THRESHOLD} min ({covered.sum():,})")
ax.scatter(fixed.lon[~covered], fixed.lat[~covered], s=9, c="#fc9272", marker="s", linewidths=0,
           label=f"cell with no station within {MAIN_THRESHOLD} min ({(~covered).sum():,})")
ax.scatter(sites.lon, sites.lat, s=22, facecolors="none", edgecolors="black", linewidths=0.8,
           label=f"candidate staging site ({len(sites):,})")
shown = stations[stations.lon.between(fixed.lon.min() - 0.2, fixed.lon.max() + 0.2)
                 & stations.lat.between(fixed.lat.min() - 0.2, fixed.lat.max() + 0.2)]
ax.scatter(shown.lon, shown.lat, s=10, c="#08519c", marker="^", linewidths=0, label="fire station")
ax.set_title(f"Fixed coverage and candidate staging sites, {REGION} region")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_aspect(1 / np.cos(np.radians(38)))
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / f"coverage_{REGION}.png", dpi=160, bbox_inches="tight")
print(f"Wrote outputs/figures/coverage_{REGION}.png")
