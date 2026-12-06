"""Step 07b: extract outdoor recreation places from the OpenStreetMap file.

WHAT THIS SCRIPT DOES
    It finds the places where people go outdoors and may use fire: campgrounds,
    picnic sites, fire rings and barbecue spots, trailheads and boat launches.
    It keeps those inside the study region plus a margin, with one position
    each, and saves them for step 08.

    There is NO predictive model in this step. It filters a map.

WHY (team request, 2026-11-18)
    The team expects more fires on holidays, from campfires and fireworks.
    A holiday flag has the same value in every cell on a day, so on its own it
    cannot change where engines go. A recreation feature tells the model WHERE
    people gather. Together, they let the model learn that holidays raise the
    risk more near campgrounds than elsewhere.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/07b_extract_recreation.py              pilot region
    .venv/bin/python -I src/07b_extract_recreation.py statewide    all of California (stage 3)

    It reads the whole 1.3 GB file once and takes about 15 minutes.

INPUTS
    data/raw/osm/california-261112.osm.pbf   (step 01) OpenStreetMap, California
    data/processed/grid.parquet              (step 02) grid cells and the pilot region

OUTPUTS
    data/interim/recreation/recreation_<region>.parquet   one row per place
    outputs/tables/recreation_by_category_<region>.csv    count per category and tag

CATEGORIES (the OpenStreetMap tags behind each)
    camp_site     tourism=camp_site, tourism=caravan_site
    picnic_fire   tourism=picnic_site, amenity=bbq, leisure=firepit
    trailhead     highway=trailhead
    boat_launch   leisure=slipway

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. A place mapped as a point keeps its position. A place mapped as an
       outline (a "way") gets the mean position of its outline points.
    2. Places mapped as multi-part outlines ("relations") are skipped. They
       are rare for these tags.
    3. A campground can be mapped twice: as an outline and as a point inside
       it. Both are kept. Counts near a cell can therefore be slightly high.
    4. The region and margin match step 07 (REGION, MARGIN_KM). The region is
       the first argument: "pilot" (the default) or "statewide".

KNOWN LIMITS
    - OpenStreetMap is mapped by volunteers. Coverage of small sites (fire
      rings, picnic tables) varies by area.
    - The map is from 2026 and is used for all years.
"""
import sys
from pathlib import Path

import numpy as np
import osmium
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PBF = ROOT / "data" / "raw" / "osm" / "california-261112.osm.pbf"
GRID = ROOT / "data" / "processed" / "grid.parquet"
OUT_DIR = ROOT / "data" / "interim" / "recreation"
TABLES = ROOT / "outputs" / "tables"

REGION = sys.argv[1] if len(sys.argv) > 1 else "pilot"      # as in step 07
assert REGION in ("pilot", "statewide"), "region must be 'pilot' or 'statewide'"
MARGIN_KM = 30        # as in step 07

CATEGORY_OF_TAG = {
    ("tourism", "camp_site"): "camp_site",
    ("tourism", "caravan_site"): "camp_site",
    ("tourism", "picnic_site"): "picnic_fire",
    ("amenity", "bbq"): "picnic_fire",
    ("leisure", "firepit"): "picnic_fire",
    ("highway", "trailhead"): "trailhead",
    ("leisure", "slipway"): "boat_launch",
}

# ---------------------------------------------------------------------------
# 1. The bounding rectangle of the region, plus the margin (as in step 07)
# ---------------------------------------------------------------------------
grid = pd.read_parquet(GRID)
cells = grid[grid.pilot_region] if REGION == "pilot" else grid
margin_lat = MARGIN_KM / 111.32
margin_lon = MARGIN_KM / (111.32 * np.cos(np.radians(cells.lat.mean())))
south, north = cells.lat.min() - margin_lat, cells.lat.max() + margin_lat
west, east = cells.lon.min() - margin_lon, cells.lon.max() + margin_lon
print(f"Region '{REGION}': {len(cells):,} grid cells. Rectangle with a {MARGIN_KM} km margin: "
      f"latitude {south:.3f} to {north:.3f}, longitude {west:.3f} to {east:.3f}")

# ---------------------------------------------------------------------------
# 2. Read the map once and keep the recreation places
# ---------------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
node_index = OUT_DIR / "node_positions.tmp"      # temporary file of point positions
node_index.unlink(missing_ok=True)

# with_locations looks up the position of every point of an outline. The two
# filters pass only points and outlines that carry one of the tags above.
reader = (osmium.FileProcessor(str(PBF))
          .with_locations(f"sparse_file_array,{node_index}")
          .with_filter(osmium.filter.EntityFilter(osmium.osm.NODE | osmium.osm.WAY))
          .with_filter(osmium.filter.TagFilter(*CATEGORY_OF_TAG)))

rows, n_seen, n_no_position = [], 0, 0
try:
    for obj in reader:
        n_seen += 1
        tag = next((kv for kv in CATEGORY_OF_TAG if obj.tags.get(kv[0]) == kv[1]), None)
        if tag is None:
            continue
        if obj.is_node():
            if not obj.location.valid():
                n_no_position += 1
                continue
            lon, lat, kind = obj.location.lon, obj.location.lat, "point"
        else:
            points = [(n.location.lon, n.location.lat) for n in obj.nodes if n.location.valid()]
            if not points:
                n_no_position += 1
                continue
            lon, lat = np.mean(points, axis=0)          # method choice 1
            kind = "outline"
        if west <= lon <= east and south <= lat <= north:
            rows.append((kind, obj.id, CATEGORY_OF_TAG[tag], f"{tag[0]}={tag[1]}", float(lon), float(lat),
                         obj.tags.get("name")))
finally:
    node_index.unlink(missing_ok=True)

print(f"Points and outlines with a recreation tag in California: {n_seen:,}. Without a position (skipped): {n_no_position}")
places = pd.DataFrame(rows, columns=["osm_kind", "osm_id", "category", "tag", "lon", "lat", "name"])
if places.empty:
    raise SystemExit("ERROR: no recreation places found. Check the region and the map file.")
out = OUT_DIR / f"recreation_{REGION}.parquet"
places.to_parquet(out, index=False)
print(f"Wrote {out.relative_to(ROOT)}: {len(places):,} places in the rectangle")

# ---------------------------------------------------------------------------
# 3. Counts by category and tag
# ---------------------------------------------------------------------------
table = places.groupby(["category", "tag", "osm_kind"]).size().unstack(fill_value=0)
table["total"] = table.sum(axis=1)
table["with_a_name"] = places.groupby(["category", "tag"]).name.apply(lambda s: s.notna().mean()).round(3)
TABLES.mkdir(parents=True, exist_ok=True)
table.to_csv(TABLES / f"recreation_by_category_{REGION}.csv")
print(f"\nPlaces by category (wrote outputs/tables/recreation_by_category_{REGION}.csv):")
print(table.to_string())
