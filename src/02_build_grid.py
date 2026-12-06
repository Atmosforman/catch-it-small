"""Step 02: build the 4 km California grid, aligned to the gridMET weather data.

WHAT THIS SCRIPT DOES
    It creates the master list of grid cells for the whole project. Every later
    step (labels, weather features, forecasts, staging) joins to this list.
    One row = one cell of about 4 km x 4 km.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/02_build_grid.py

INPUTS (all from step 01)
    data/raw/gridmet/erc/erc_2012.nc       cell positions of the weather grid
    data/raw/census/tl_2020_us_state.zip   California boundary
    data/raw/calfire/sra.geojson           fire-protection jurisdiction polygons
    data/raw/calfire/admin_units.geojson   CAL FIRE administrative unit boundaries

OUTPUTS
    data/processed/grid.parquet            one row per cell (columns listed below)
    outputs/figures/grid_jurisdiction.png  a map, to check the result by eye
    outputs/figures/grid_pilot_region.png  a map of the pilot region

COLUMNS IN grid.parquet
    cell_id            unique cell number (see "cell_id" below)
    iy, ix             row and column of the cell in the full US weather grid
    lat, lon           cell center, in degrees
    has_weather        False where gridMET has no values (open water)
    sra_frac           share of the cell in State Responsibility Area (CAL FIRE)
    fra_frac           share in Federal Responsibility Area
    lra_frac           share in Local Responsibility Area
    none_frac          share in none of the three (for example ocean or large lakes)
    main_jurisdiction  the largest of the four shares: SRA, FRA, LRA or NONE
    x_m, y_m           cell center in meters (California Albers), for distances
    area_km2           approximate cell area
    unit_code          CAL FIRE administrative unit of the cell center (for example "TCU")
    unit_name          the unit's full name
    unit_dist_km       0 if the center is inside the unit outline. Otherwise the
                       distance to the nearest unit, which the cell is then given.
    pilot_region       True if the cell is in one of the PILOT_UNITS

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. We reuse gridMET's own cell positions and do not draw a new grid.
       Weather values then match cells exactly, with no resampling.
    2. A cell belongs to California if its CENTER is inside the state boundary.
       Cells on the border are in or out as a whole.
    3. Jurisdiction shares are estimated, not computed exactly. We place a
       5 x 5 lattice of 25 evenly spaced points in each cell and count how many
       land in each type of polygon. Shares therefore move in steps of 4 percent.
       An exact overlap of 25,000 cells with 20,000 polygons would need more
       memory than the 8 GB laptop has, for no real gain at this cell size.
    4. This script does NOT remove any cells. It records the jurisdiction
       shares and leaves the choice of study area (for example "SRA share
       above 50 percent") to later steps, so that choice stays visible.
    5. The pilot region is four neighboring CAL FIRE units in the central
       Sierra foothills (decision of 2026-11-13). The project builds and tests
       the forecast and the staging model there first, then runs statewide.
       The teaching team asked for this order. No single unit has enough fire
       events: the best one has 148 in 14 years. The four units have 370, and
       the best label quality in the state (see outputs/tables/labels_by_unit.csv,
       written by step 06).

cell_id
    cell_id = iy * (number of columns in the full grid) + ix.
    It can be turned back into a row and a column, so any cell can be found in
    any gridMET file without a lookup table.
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely
import xarray as xr

matplotlib.use("Agg")              # draw figures to files, without opening a window
import matplotlib.pyplot as plt    # noqa: E402  (must come after the line above)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent   # the project folder
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
LATTICE = 5              # 5 x 5 = 25 test points per cell (method choice 3)
CALIFORNIA_FIPS = "06"   # the Census code for California

# The pilot region (method choice 5): Nevada-Yuba-Placer, Amador-El Dorado,
# Tuolumne-Calaveras and Madera-Mariposa-Merced.
PILOT_UNITS = ["NEU", "AEU", "TCU", "MMU"]

# ---------------------------------------------------------------------------
# 1. Read the cell positions from one gridMET file
# ---------------------------------------------------------------------------
# All gridMET files share one grid, so any single file gives the positions.
ds = xr.open_dataset(RAW / "gridmet" / "erc" / "erc_2012.nc")

# The file holds one data variable with three dimensions (day, lat, lon).
# We find it by shape, so the script does not depend on its exact name.
var = [v for v in ds.data_vars if ds[v].ndim == 3][0]

lat, lon = ds["lat"].values, ds["lon"].values   # cell-center coordinates
res_lat = abs(lat[1] - lat[0])                  # cell height in degrees (1/24)
res_lon = abs(lon[1] - lon[0])                  # cell width in degrees (1/24)
print(f"gridMET grid: {len(lat)} rows x {len(lon)} columns = {len(lat) * len(lon):,} cells. "
      f"Cell size {res_lat:.5f} x {res_lon:.5f} degrees. Variable: {var}")

# ---------------------------------------------------------------------------
# 2. Keep the cells whose center is inside California
# ---------------------------------------------------------------------------
states = gpd.read_file(f"zip://{RAW / 'census' / 'tl_2020_us_state.zip'}")
# to_crs(4326) converts the boundary to the same latitude / longitude system
# (WGS84) that gridMET uses.
ca = states[states.STATEFP == CALIFORNIA_FIPS].to_crs(4326)
ca_poly = ca.geometry.iloc[0]

# First cut a rectangle around California (fast), then test each cell center
# against the true boundary (exact).
west, south, east, north = ca_poly.bounds
iy = np.where((lat >= south - res_lat) & (lat <= north + res_lat))[0]   # rows in the rectangle
ix = np.where((lon >= west - res_lon) & (lon <= east + res_lon))[0]     # columns in the rectangle
gx, gy = np.meshgrid(lon[ix], lat[iy])             # center coordinates of each cell in the rectangle
giy, gix = np.meshgrid(iy, ix, indexing="ij")      # row and column numbers of the same cells
inside = shapely.contains_xy(ca_poly, gx, gy)      # True where the center is in California
print(f"Cells in the California bounding box: {inside.size:,}. Centers inside California: {inside.sum():,}")

# gridMET stores "no value" over open water. We read four days spread across
# the year. A cell counts as having weather if any of the four holds a value.
sample_days = ds[var].isel(lat=iy, lon=ix, day=[0, 100, 200, 300]).values
has_weather = np.isfinite(sample_days).any(axis=0)

grid = pd.DataFrame({
    "cell_id": (giy * len(lon) + gix)[inside],
    "iy": giy[inside],
    "ix": gix[inside],
    "lat": gy[inside],
    "lon": gx[inside],
    "has_weather": has_weather[inside],
})
print(f"Cells with weather data: {grid.has_weather.sum():,}. Without: {(~grid.has_weather).sum():,}")

# ---------------------------------------------------------------------------
# 3. Estimate each cell's jurisdiction shares
# ---------------------------------------------------------------------------
# Each polygon in this file is labeled SRA (state), FRA (federal) or LRA (local).
sra = gpd.read_file(RAW / "calfire" / "sra.geojson")
n_polygons_read = len(sra)
# Drop records that have no shape. The count is printed so nothing is lost silently.
sra = sra[sra.geometry.notna() & ~sra.geometry.is_empty]
print(f"Jurisdiction polygons read: {n_polygons_read:,}. With a shape: {len(sra):,}. "
      f"By class: {sra.SRA.value_counts().to_dict()}")

# Build the 25 test points for every cell. `offsets` are the positions of the
# lattice points relative to the cell center, as a fraction of the cell size:
# -0.4, -0.2, 0, 0.2, 0.4.
offsets = (np.arange(LATTICE) + 0.5) / LATTICE - 0.5
ox, oy = np.meshgrid(offsets * res_lon, offsets * res_lat)
px = (grid.lon.values[:, None] + ox.ravel()[None, :]).ravel()
py = (grid.lat.values[:, None] + oy.ravel()[None, :]).ravel()
points = gpd.GeoDataFrame({"cell_id": np.repeat(grid.cell_id.values, LATTICE ** 2)},
                          geometry=gpd.points_from_xy(px, py), crs=4326)

# For each point, find the polygon it falls in (if any). A point on the shared
# edge of two polygons would match both. We keep its first match, so each point
# counts once.
hits = gpd.sjoin(points, sra[["SRA", "geometry"]], how="left", predicate="within")
hits = hits[~hits.index.duplicated(keep="first")]
print(f"Lattice points: {len(points):,}. Points inside a jurisdiction polygon: {hits.SRA.notna().sum():,}")

# Share = points of that class in the cell / 25.
shares = hits.groupby("cell_id").SRA.value_counts().unstack(fill_value=0) / LATTICE ** 2
for cls in ["SRA", "FRA", "LRA"]:
    cls_share = shares[cls] if cls in shares else pd.Series(dtype=float)
    grid[f"{cls.lower()}_frac"] = grid.cell_id.map(cls_share).fillna(0.0)
grid["none_frac"] = (1 - grid[["sra_frac", "fra_frac", "lra_frac"]].sum(axis=1)).clip(lower=0).round(4)
share_columns = ["sra_frac", "fra_frac", "lra_frac", "none_frac"]
grid["main_jurisdiction"] = grid[share_columns].idxmax(axis=1).str.replace("_frac", "").str.upper()

# ---------------------------------------------------------------------------
# 4. Add coordinates in meters and the cell area
# ---------------------------------------------------------------------------
# Degrees are not a constant distance, so distances need a projected system.
# EPSG:3310 (California Albers) is the standard one for statewide work.
centers_m = gpd.GeoSeries(gpd.points_from_xy(grid.lon, grid.lat), crs=4326).to_crs(3310)
grid["x_m"], grid["y_m"] = centers_m.x.values, centers_m.y.values

# One degree of latitude is about 111.32 km. One degree of longitude shrinks
# with the cosine of the latitude. Cells are therefore narrower in the north.
grid["area_km2"] = (res_lat * 111.32) * (res_lon * 111.32 * np.cos(np.radians(grid.lat)))

# ---------------------------------------------------------------------------
# 5. Add each cell's CAL FIRE unit and mark the pilot region
# ---------------------------------------------------------------------------
units = gpd.read_file(RAW / "calfire" / "admin_units.geojson")[["UNIT", "UNITCODE", "geometry"]].to_crs(3310)
units["geometry"] = units.geometry.buffer(0)   # rebuilds any outline that crosses itself, without moving it
print(f"CAL FIRE unit areas read: {len(units)}")
assert set(PILOT_UNITS) <= set(units.UNITCODE), "a pilot unit code is not in the unit file"

# The nearest unit to each cell center. Distance 0 means the center is inside
# the outline. A few centers on the coast or the state border fall just outside
# every outline. They get the nearest unit, and the distance is kept so the
# choice stays visible.
cells_m = gpd.GeoDataFrame({"cell_id": grid.cell_id.values},
                           geometry=gpd.points_from_xy(grid.x_m, grid.y_m), crs=3310)
nearest = gpd.sjoin_nearest(cells_m, units, how="left", distance_col="dist_m").drop_duplicates("cell_id")
assert len(nearest) == len(grid) and (nearest.cell_id.values == grid.cell_id.values).all()
grid["unit_code"] = nearest.UNITCODE.values
grid["unit_name"] = nearest.UNIT.values
grid["unit_dist_km"] = (nearest.dist_m.values / 1000).round(2)
grid["pilot_region"] = grid.unit_code.isin(PILOT_UNITS)
outside = grid[grid.unit_dist_km > 0]
print(f"Cell centers inside a unit outline: {len(grid) - len(outside):,}. Outside every outline: {len(outside):,} "
      f"(given the nearest unit; largest distance {grid.unit_dist_km.max():.1f} km; "
      f"{(outside.sra_frac > 0.5).sum()} of them are SRA-majority)")
pilot = grid[grid.pilot_region]
print(f"Pilot region {PILOT_UNITS}: {len(pilot):,} cells, of which {(pilot.sra_frac > 0.5).sum():,} are SRA-majority")
print(pilot.groupby("unit_code").agg(cells=("cell_id", "size"), sra_majority_cells=("sra_frac", lambda v: (v > 0.5).sum())).to_string())

# ---------------------------------------------------------------------------
# 6. Save the table and print the checks
# ---------------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
grid.to_parquet(OUT / "grid.parquet", index=False)
print(f"\nWrote data/processed/grid.parquet: {len(grid):,} rows, {grid.shape[1]} columns")
# Sanity check: the cell areas should add up to about the area of California.
print(f"Total cell area: {grid.area_km2.sum():,.0f} km2 (California is about 423,970 km2)")
print(f"Cell area range: {grid.area_km2.min():.1f} to {grid.area_km2.max():.1f} km2")
print("Cells by main jurisdiction:", grid.main_jurisdiction.value_counts().to_dict())
for threshold in (0.0, 0.2, 0.5):
    print(f"Cells with SRA share above {threshold:.0%}: {(grid.sra_frac > threshold).sum():,}")

# ---------------------------------------------------------------------------
# 7. Draw maps to check the result by eye
# ---------------------------------------------------------------------------
# Expected picture: federal land (FRA) along the Sierra Nevada and the deserts,
# state land (SRA) in the foothills and coast ranges, local land (LRA) in the
# Central Valley and the cities.
colors = {"SRA": "#d95f02", "FRA": "#1b9e77", "LRA": "#7570b3", "NONE": "#cccccc"}
fig, ax = plt.subplots(figsize=(7, 8))
for cls, color in colors.items():
    cells = grid[grid.main_jurisdiction == cls]
    ax.scatter(cells.lon, cells.lat, s=1.2, c=color, marker="s", linewidths=0,
               label=f"{cls} ({len(cells):,} cells)")
ca.boundary.plot(ax=ax, color="black", linewidth=0.5)
ax.set_title("4 km grid cells by main fire-protection jurisdiction")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(markerscale=8, loc="upper right", frameon=False)
ax.set_aspect(1 / np.cos(np.radians(37)))   # keeps California's shape true at its mid-latitude
fig.savefig(ROOT / "outputs" / "figures" / "grid_jurisdiction.png", dpi=160, bbox_inches="tight")
print("Wrote outputs/figures/grid_jurisdiction.png")

# Second map: the pilot region. Dark cells are SRA-majority cells in the pilot
# units. Those are the cells the pilot forecast and staging model work on.
fig, ax = plt.subplots(figsize=(7, 8))
ax.scatter(grid.lon, grid.lat, s=1.2, c="#dddddd", marker="s", linewidths=0, label="other cells")
ax.scatter(pilot.lon, pilot.lat, s=1.2, c="#f4b183", marker="s", linewidths=0,
           label=f"pilot units ({len(pilot):,} cells)")
pilot_sra = pilot[pilot.sra_frac > 0.5]
ax.scatter(pilot_sra.lon, pilot_sra.lat, s=1.2, c="#c00000", marker="s", linewidths=0,
           label=f"pilot, SRA-majority ({len(pilot_sra):,} cells)")
units.to_crs(4326).boundary.plot(ax=ax, color="black", linewidth=0.3)
ax.set_title("Pilot region: " + ", ".join(PILOT_UNITS))
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(markerscale=8, loc="upper right", frameon=False)
ax.set_aspect(1 / np.cos(np.radians(37)))
fig.savefig(ROOT / "outputs" / "figures" / "grid_pilot_region.png", dpi=160, bbox_inches="tight")
print("Wrote outputs/figures/grid_pilot_region.png")
