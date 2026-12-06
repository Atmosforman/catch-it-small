"""Step 10b: ground the fleet size K in CAL FIRE's published engine counts.

WHAT THIS SCRIPT DOES
    Step 11 stages K mobile engines on top of the fire stations. Until now K
    was a set of test values (5, 10, 20, 40) from the handoff plan, because
    engine counts per unit are not public. This script gives K a real-world
    scale. It splits CAL FIRE's statewide engine count across its units and
    estimates two numbers for the study region:
      - how many CAL FIRE engines the region holds, and
      - how many extra engines could plausibly be moved INTO it (option A).

    There is NO predictive model in this step. It counts and multiplies.

OPTION A (chosen by the team lead, 2026-11-23)
    K = engines moved in from OTHER units, as CAL FIRE does when it
    pre-positions engines ahead of dangerous fire weather. No station in the
    region gives up its engine, so station coverage stays as step 10 built
    it. This matches what step 11 already assumes.

THE PUBLISHED NUMBERS (docs/CA_StateBudget26-27_CALFIREENGINES.pdf,
Governor's Budget Summary 2026-27, Natural Resources, pages 51 to 53)
    - "expanded the fleet to a total of 356 engines"           (STATEWIDE_ENGINES)
    - "purchase 42 fire engines ... Since 2023, this additional equipment
      has been staffed during periods of elevated fire weather or to provide
      coverage for extended assignments of other engines"      (SURGE_ENGINES)
    - "It operates 237 fire stations"                          (a check on the station count)
    The surge engines are the closest published match to K: extra engines,
    staffed on dangerous days, sent where they are needed.

HOW THE STATEWIDE COUNTS ARE SPLIT
    A unit's share of the state total is estimated four ways (see the
    discussion of 2026-11-23 in docs/Project Status.md):
      state_stations   share of active state fire stations (types FSB and
                       FSAB). The preferred share: CAL FIRE houses its engines
                       at its stations.
      sra_area         share of State Responsibility Area land
      summer_fires     share of recorded June-September wildfires in
                       SRA-majority cells, 2012-2020 (where the work is)
      population       share of 2020 Census population. Shown only as a
                       warning: cities have their own fire departments, so
                       population is a poor guide to CAL FIRE engines.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/10b_ground_fleet_size.py

INPUTS
    data/processed/grid.parquet                    (step 02) cells with their CAL FIRE unit
    data/raw/calfire/facilities.geojson            (step 01) fire stations
    data/raw/census/tl_2020_06_tabblock20.zip      (step 01) Census population
    data/interim/fpa_fod_ca_matched.parquet        (step 05) recorded wildfires with their cell

OUTPUTS
    outputs/tables/fleet_size_shares_<region>.csv     share of the state total per unit, four ways
    outputs/tables/fleet_size_grounding_<region>.csv  engines in the region and the grounded K values

KNOWN LIMITS
    - Assumes engines are spread like stations. Some stations hold two
      engines, some none in the off season.
    - Assumes all 356 engines are staffed in June to September (peak
      staffing). The budget says peak staffing now runs nine months a year.
    - The budget does not say whether the 42 surge engines are inside the 356.
      They are kept separate here.
    - Contract counties (CAL FIRE pays a county to protect its SRA) are units
      in the grid but have few or no state stations. Their engines are not in
      the 356.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
REGION = "pilot"
PILOT_UNITS = ["NEU", "AEU", "TCU", "MMU"]      # as in step 02
STATEWIDE_ENGINES = 356                         # budget summary 2026-27, page 52
SURGE_ENGINES = 42                              # budget summary 2026-27, page 53
BUDGET_STATIONS = 237                           # budget summary 2026-27, page 51
STATE_STATION_TYPES = ["FSB", "FSAB"]           # state stations, as in step 10
N_GRID_COLUMNS = 1386
RES = 1 / 24                                    # gridMET cell size in degrees

# ---------------------------------------------------------------------------
# 1. Place things in grid cells, then in units
# ---------------------------------------------------------------------------
grid = pd.read_parquet(PROCESSED / "grid.parquet")
corner = grid.iloc[0]
unit_of_cell = grid.set_index("cell_id").unit_code


def cell_of(lat, lon):
    """Grid cell id of each position (same formula as steps 08 and 10)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return (np.rint(corner.iy + (corner.lat - lat) / RES).astype(int) * N_GRID_COLUMNS
            + np.rint(corner.ix + (lon - corner.lon) / RES).astype(int))


# Active state fire stations
fac = gpd.read_file(ROOT / "data" / "raw" / "calfire" / "facilities.geojson").to_crs(4326)
stations = fac[fac.TYPE.isin(STATE_STATION_TYPES) & (fac.FACILITY_STATUS == "Active") & ~fac.geometry.is_empty]
station_unit = pd.Series(cell_of(stations.geometry.y, stations.geometry.x)).map(unit_of_cell)
print(f"Active state fire stations in the CAL FIRE file: {len(stations)} (budget: {BUDGET_STATIONS}). "
      f"Placed in a unit: {station_unit.notna().sum()}")

# SRA land area
grid["sra_km2"] = grid.sra_frac * grid.area_km2

# Recorded summer wildfires in SRA-majority cells
fires = pd.read_parquet(ROOT / "data" / "interim" / "fpa_fod_ca_matched.parquet", columns=["cell_id", "discovery"])
fires = fires[pd.to_datetime(fires.discovery).dt.month.between(6, 9)
              & fires.cell_id.isin(grid.loc[grid.sra_frac > 0.5, "cell_id"])]
fire_unit = fires.cell_id.map(unit_of_cell)

# Population (2020 Census blocks, placed by their interior point)
blocks = pyogrio.read_dataframe(f"zip://{ROOT}/data/raw/census/tl_2020_06_tabblock20.zip", read_geometry=False,
                                columns=["INTPTLAT20", "INTPTLON20", "POP20"])
block_unit = pd.Series(cell_of(blocks.INTPTLAT20, blocks.INTPTLON20)).map(unit_of_cell)

# ---------------------------------------------------------------------------
# 2. Each unit's share of the state total, four ways
# ---------------------------------------------------------------------------
counts = pd.DataFrame({
    "state_stations": station_unit.value_counts(),
    "sra_area": grid.groupby("unit_code").sra_km2.sum(),
    "summer_fires": fire_unit.value_counts(),
    "population": blocks.POP20.groupby(block_unit.values).sum(),
}).fillna(0)
shares = counts / counts.sum()
TABLES.mkdir(parents=True, exist_ok=True)
shares.round(4).to_csv(TABLES / f"fleet_size_shares_{REGION}.csv", index_label="unit_code")
region_share = shares.loc[PILOT_UNITS].sum()
print("\nShare of the state total (wrote outputs/tables/fleet_size_shares_pilot.csv):")
show = shares.loc[PILOT_UNITS].copy()
show.loc["four units"] = region_share
print((show * 100).round(1).to_string())

# ---------------------------------------------------------------------------
# 3. Engines in the region, and the grounded K values (option A)
# ---------------------------------------------------------------------------
rows = []
for basis in ("state_stations", "sra_area", "summer_fires", "population"):
    s = region_share[basis]
    rows.append({"share_basis": basis, "region_share": s,
                 "engines_in_region": STATEWIDE_ENGINES * s,
                 "engines_in_other_units": STATEWIDE_ENGINES * (1 - s),
                 "surge_engines_for_region": SURGE_ENGINES * s})
grounding = pd.DataFrame(rows)
grounding.round(3).to_csv(TABLES / f"fleet_size_grounding_{REGION}.csv", index=False)
print(f"\nEngines (wrote outputs/tables/fleet_size_grounding_{REGION}.csv). Statewide {STATEWIDE_ENGINES} engines, "
      f"{SURGE_ENGINES} surge engines:")
print(grounding.round(1).to_string(index=False))

main = grounding.set_index("share_basis")
k_station = int(round(main.loc["state_stations", "surge_engines_for_region"]))
k_fires = int(round(main.loc["summer_fires", "surge_engines_for_region"]))
outside = main.loc["state_stations", "engines_in_other_units"]
print(f"\nGrounded K (option A): the region's share of the {SURGE_ENGINES} surge engines is "
      f"{k_station} by stations and {k_fires} by fires.")
print(f"For scale: the other units hold about {outside:.0f} engines. K = 5, 10, 20 and 40 would be "
      + ", ".join(f"{k / outside:.1%}" for k in (5, 10, 20, 40)) + " of them.")
