"""Step 07: extract the roads of the study region from the OpenStreetMap file.

WHAT THIS SCRIPT DOES
    The OpenStreetMap file holds every mapped object in California: roads,
    buildings, rivers, shops. This script reads it once and keeps only the
    roads a fire engine can drive, inside the study region plus a margin.
    It saves them in a table that later steps read quickly.

    There is NO predictive model in this step. It filters a map.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/07_extract_roads.py              pilot region
    .venv/bin/python -I src/07_extract_roads.py statewide    all of California (stage 3)

    It takes a few minutes for the pilot and longer statewide, because it must
    read the whole 1.3 GB file.

INPUTS
    data/raw/osm/california-261112.osm.pbf   (step 01) OpenStreetMap, California
    data/processed/grid.parquet              (step 02) grid cells and the pilot region

OUTPUTS
    data/interim/roads/roads_<region>.parquet     one row per road piece
    outputs/tables/roads_by_class_<region>.csv    count and length per road class

COLUMNS
    way_id      OpenStreetMap's number for the road piece
    highway     road class, for example "primary" or "residential"
    maxspeed    posted speed limit as written in the map (often empty)
    oneway      "yes" if the map marks the road as one-way (often empty)
    access      access rule as written in the map, for example "private" (often empty)
    node_ids    the numbers of the points along the road, in order
    lons, lats  the positions of those points
    length_km   length of the road piece

WHO USES THE OUTPUT
    Step 08   distance from each grid cell to the nearest road (a model feature)
    Phase 5   the road network for drive times. node_ids let that step join
              road pieces where they meet.

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. The region is the first argument. "pilot" (the default) means the
       pilot units in the grid (step 02). "statewide" means every cell.
    2. Roads are kept if any of their points is inside the region's bounding
       rectangle plus MARGIN_KM. The margin exists because an engine can start
       outside the region and a route can leave the region and come back.
    3. Only the classes in DRIVABLE are kept. Footpaths, cycleways, and roads
       under construction are dropped. Private and restricted roads are KEPT
       and carry their "access" value, so the next step can decide.
    4. Positions of the 100+ million map points are held in a temporary file on
       disk, not in memory. The script deletes that file when it ends.
    5. The points of the kept roads are packed into three long compact arrays
       (point numbers, longitudes, latitudes) plus the position where each road
       starts. Holding each point as a separate Python number would take about
       4.5 GB statewide; the packed arrays take about a quarter of that. The
       output file is the same either way (changed 2026-11-24 for stage 3).
"""
import sys
from array import array
from pathlib import Path

import numpy as np
import osmium
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PBF = ROOT / "data" / "raw" / "osm" / "california-261112.osm.pbf"
GRID = ROOT / "data" / "processed" / "grid.parquet"
OUT_DIR = ROOT / "data" / "interim" / "roads"
TABLES = ROOT / "outputs" / "tables"

REGION = sys.argv[1] if len(sys.argv) > 1 else "pilot"      # method choice 1
assert REGION in ("pilot", "statewide"), "region must be 'pilot' or 'statewide'"
MARGIN_KM = 30        # margin around the region (method choice 2)

# Road classes a fire engine can drive. "_link" classes are ramps.
# "track" is an unpaved forest or farm road. "service" is an access road.
DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary",
            "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
            "unclassified", "residential", "living_street", "road", "service", "track"}

# ---------------------------------------------------------------------------
# 1. The bounding rectangle of the region, plus the margin
# ---------------------------------------------------------------------------
grid = pd.read_parquet(GRID)
cells = grid[grid.pilot_region] if REGION == "pilot" else grid
margin_lat = MARGIN_KM / 111.32                                              # km to degrees of latitude
margin_lon = MARGIN_KM / (111.32 * np.cos(np.radians(cells.lat.mean())))     # degrees of longitude are shorter
south, north = cells.lat.min() - margin_lat, cells.lat.max() + margin_lat
west, east = cells.lon.min() - margin_lon, cells.lon.max() + margin_lon
print(f"Region '{REGION}': {len(cells):,} grid cells. Rectangle with a {MARGIN_KM} km margin: "
      f"latitude {south:.3f} to {north:.3f}, longitude {west:.3f} to {east:.3f}")

# ---------------------------------------------------------------------------
# 2. Read the map once and keep the drivable roads in the rectangle
# ---------------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
node_index = OUT_DIR / "node_positions.tmp"      # temporary file (method choice 4)
node_index.unlink(missing_ok=True)

# A road in the file lists point numbers only. "with_locations" looks up each
# point's position. The two filters make the reader skip everything that is
# not a line with a "highway" tag, which is how OpenStreetMap marks roads.
reader = (osmium.FileProcessor(str(PBF))
          .with_locations(f"sparse_file_array,{node_index}")
          .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
          .with_filter(osmium.filter.KeyFilter("highway")))

rows, n_highway, n_drivable, n_missing_points = [], 0, 0, 0
# The packed points of all kept roads (method choice 5). Road r's points are
# at positions starts[r] up to starts[r + 1] in the three arrays.
all_ids, all_lons, all_lats, starts = array("q"), array("d"), array("d"), array("q", [0])
try:
    for way in reader:
        n_highway += 1
        highway = way.tags.get("highway")
        if highway not in DRIVABLE:
            continue
        n_drivable += 1
        ids, lons, lats = [], [], []
        for node in way.nodes:
            if node.location.valid():
                ids.append(node.ref)
                lons.append(node.location.lon)
                lats.append(node.location.lat)
            else:
                n_missing_points += 1
        if len(ids) < 2:
            continue                      # a road needs two points or more
        if not any(west <= x <= east and south <= y <= north for x, y in zip(lons, lats)):
            continue                      # no point in the rectangle
        rows.append((way.id, highway, way.tags.get("maxspeed"), way.tags.get("oneway"), way.tags.get("access")))
        all_ids.extend(ids)
        all_lons.extend(lons)
        all_lats.extend(lats)
        starts.append(len(all_ids))
        if n_highway % 500_000 == 0:
            print(f"    read {n_highway:,} lines with a highway tag, kept {len(rows):,} roads so far", flush=True)
finally:
    node_index.unlink(missing_ok=True)

print(f"Lines with a highway tag in California: {n_highway:,}")
print(f"    of a drivable class: {n_drivable:,}")
print(f"    drivable and in the rectangle (kept): {len(rows):,}")
print(f"    points with no position (skipped): {n_missing_points:,}")
if not rows:
    raise SystemExit("ERROR: no roads found. Check the region and the map file.")

roads = pd.DataFrame(rows, columns=["way_id", "highway", "maxspeed", "oneway", "access"])
del rows
assert roads.way_id.is_unique, "a road appears twice"
starts = np.frombuffer(starts, dtype=np.int64)
all_lons, all_lats = np.frombuffer(all_lons, dtype=np.float64), np.frombuffer(all_lats, dtype=np.float64)
print(f"Points along the kept roads: {len(all_lons):,}", flush=True)


# ---------------------------------------------------------------------------
# 3. Length of each road piece
# ---------------------------------------------------------------------------
def length_km(lons, lats):
    """Length of one road piece: the sum of the straight distances between its points.

    Uses the haversine formula, which gives the distance over the Earth's
    curved surface between two positions in degrees.
    """
    lon, lat = np.radians(lons), np.radians(lats)
    a = np.sin(np.diff(lat) / 2) ** 2 + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2
    return float((2 * 6371.0088 * np.arcsin(np.sqrt(a))).sum())


roads["length_km"] = [length_km(all_lons[a:b], all_lats[a:b]) for a, b in zip(starts[:-1], starts[1:])]

# ---------------------------------------------------------------------------
# 4. Save, and print the counts by class
# ---------------------------------------------------------------------------
# The file holds one row per road, with its points as lists. The lists are
# built straight from the packed arrays (method choice 5).
table = pa.Table.from_pandas(roads.drop(columns="length_km"), preserve_index=False)
offsets = pa.array(starts)
for name, values in (("node_ids", np.frombuffer(all_ids, dtype=np.int64)), ("lons", all_lons), ("lats", all_lats)):
    table = table.append_column(name, pa.ListArray.from_arrays(offsets, pa.array(values)))
table = table.append_column("length_km", pa.array(roads.length_km.values))
out = OUT_DIR / f"roads_{REGION}.parquet"
pq.write_table(table, out)
del table
print(f"Wrote {out.relative_to(ROOT)}: {len(roads):,} road pieces, {roads.length_km.sum():,.0f} km, "
      f"{out.stat().st_size / 1e6:.0f} MB")

by_class = roads.groupby("highway").agg(road_pieces=("way_id", "size"), length_km=("length_km", "sum"),
                                        with_speed_limit=("maxspeed", lambda s: s.notna().mean()),
                                        marked_private_or_no=("access", lambda s: s.isin(["private", "no"]).mean()))
by_class = by_class.sort_values("length_km", ascending=False).round(3)
TABLES.mkdir(parents=True, exist_ok=True)
by_class.to_csv(TABLES / f"roads_by_class_{REGION}.csv")
print(f"\nRoads by class (wrote outputs/tables/roads_by_class_{REGION}.csv):")
print(by_class.to_string(formatters={"length_km": "{:,.0f}".format, "with_speed_limit": "{:.1%}".format,
                                     "marked_private_or_no": "{:.1%}".format}))
