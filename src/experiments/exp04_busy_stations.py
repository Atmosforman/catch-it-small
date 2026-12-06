"""Experiment 04: how often is the nearest fire station busy when a fire starts?

THIS IS AN EXPERIMENT, NOT A PIPELINE STEP
    It measures one known limit of step 11: the staging model treats every
    station and engine as free all day, so one engine can "cover" several
    fires at once. It changes no pipeline file. The result decides whether
    "busy engines" (backup coverage) is worth adding to the staging model.

THE QUESTION
    When a fire starts, is the station that would answer it still busy with an
    earlier fire? If so, does another free station still reach the fire within
    20 minutes?

ASSUMPTIONS (this experiment only)
    - Each fire is answered by its FIRST-DUE station: the station with the
      shortest road time to the fire's cell, if within MINUTES.
    - That station is busy from the fire's discovery until a busy END. Three
      versions are reported:
        containment   the record's containment time, capped at CAP_HOURS.
                      Fires with no containment time use FALLBACK_HOURS.
        fixed 2 h     two hours after discovery
        fixed 4 h     four hours after discovery
    - A fire has NO FREE STATION if every station that reaches its cell within
      MINUTES is busy at its discovery time.

THE FIRES
    Recorded wildfires (FPA FOD) in the pilot study cells, June to September
    2012 to 2020: the same 4,464 fires as experiment 03. Only fires within
    reach of a station and with a known discovery time are checked.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/experiments/exp04_busy_stations.py

    About 1 minute.

INPUTS
    data/interim/fpa_fod/FPA_FOD_20221014.sqlite   (step 05) recorded wildfires with times
    data/processed/grid.parquet                    (step 02) grid corner, to place fires in cells
    data/processed/cell_traits_pilot.parquet       (step 08) study cells
    data/processed/drive_times_pilot.parquet       (step 10) road minutes from each station to each cell

OUTPUTS
    outputs/tables/experiment_busy_stations_pilot.csv   one row per busy-end version and period

LIMITS
    - One engine per fire. CAL FIRE often sends several engines to a new fire,
      so the real busy share is probably higher.
    - Containment is not when the engine leaves. Crews often stay to put out
      the last of the fire. The 4-hour version is closer to that.
    - The containment time is missing for about 35% of fires.
    - Today's stations and roads are used for all years.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FPA_SQLITE = ROOT / "data" / "interim" / "fpa_fod" / "FPA_FOD_20221014.sqlite"
REGION = "pilot"
YEARS = (2012, 2020)
PERIODS = {"2012-2020": range(2012, 2021), "2019-2020": range(2019, 2021)}   # 2019-2020 = the pipeline test years
SEASON_MONTHS = (6, 9)
MINUTES = 20                      # the project's response time
CAP_HOURS = 24                    # longest busy time from a containment record
FALLBACK_HOURS = 2                # busy time when the containment time is missing
LARGE_ACRES = 10
N_GRID_COLUMNS = 1386
RES = 1 / 24                      # gridMET cell size in degrees
EXPECTED_FIRES = 4464             # experiment 03's count, a cross-check

# ---------------------------------------------------------------------------
# 1. Fires with discovery and containment times
# ---------------------------------------------------------------------------
cells = set(pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet").cell_id)
corner = pd.read_parquet(PROCESSED / "grid.parquet").iloc[0]
con = sqlite3.connect(f"file:{FPA_SQLITE}?mode=ro", uri=True)    # mode=ro: open read-only
f = pd.read_sql("select FIRE_YEAR, DISCOVERY_DOY, DISCOVERY_TIME, CONT_DOY, CONT_TIME, FIRE_SIZE, LATITUDE, LONGITUDE "
                f"from Fires where STATE = 'CA' and FIRE_YEAR between {YEARS[0]} and {YEARS[1]}", con)
con.close()
# Grid cell of each fire (same formula as steps 08 and 10b)
f["cell_id"] = (np.rint(corner.iy + (corner.lat - f.LATITUDE) / RES).astype(int) * N_GRID_COLUMNS
                + np.rint(corner.ix + (f.LONGITUDE - corner.lon) / RES).astype(int))
jan1 = pd.to_datetime(f.FIRE_YEAR.astype(str) + "-01-01")
f["day"] = jan1 + pd.to_timedelta(f.DISCOVERY_DOY - 1, unit="D")
keep = f.cell_id.isin(cells) & f.day.dt.month.between(*SEASON_MONTHS)
f, jan1 = f[keep].copy(), jan1[keep]
assert len(f) == EXPECTED_FIRES, "the fires do not match experiment 03"


def clock(day, hhmm):
    """A date plus an 'HHMM' text time. NaT when the time is missing."""
    t = pd.to_numeric(hhmm, errors="coerce")
    return day + pd.to_timedelta((t // 100) * 60 + t % 100, unit="m")


f["start"] = clock(f.day, f.DISCOVERY_TIME)
f["contained"] = clock(jan1 + pd.to_timedelta(f.CONT_DOY - 1, unit="D"), f.CONT_TIME)
f["hours"] = (f.contained - f.start).dt.total_seconds() / 3600
f.loc[f.hours < 0, "hours"] = np.nan            # a containment before discovery is a record error
h = f.hours.dropna()
print(f"Fires: {len(f):,}. Discovery time known: {f.start.notna().mean():.1%}. "
      f"Containment time known: {f.hours.notna().mean():.1%}")
print(f"Hours from discovery to containment (n = {len(h):,}): median {h.median():.1f}, "
      f"75th percentile {h.quantile(.75):.1f}, 90th {h.quantile(.9):.1f}; over {CAP_HOURS} h {(h > CAP_HOURS).mean():.1%}")

# Fires per season day: do fires start on the same days?
all_days = pd.DatetimeIndex([d for y in range(YEARS[0], YEARS[1] + 1)
                             for d in pd.date_range(f"{y}-06-01", f"{y}-09-30")])
per_day = f.groupby("day").size().reindex(all_days, fill_value=0)
print("Share of season days by fires in the region: "
      + ", ".join(f"{k}{'+' if k == 5 else ''}: {v:.1%}"
                  for k, v in per_day.clip(upper=5).value_counts(normalize=True).sort_index().items()))
print(f"Fires that start on a day with another fire in the region: {(f.day.map(per_day) > 1).mean():.1%}")

# ---------------------------------------------------------------------------
# 2. Stations that reach each fire, and its first-due station
# ---------------------------------------------------------------------------
times = pd.read_parquet(PROCESSED / f"drive_times_{REGION}.parquet")
st = times[(times.source_type == "station") & (times.road_minutes <= MINUTES)]
reach = st.groupby("cell_id").source_id.apply(frozenset)
first_due = st.sort_values("road_minutes").drop_duplicates("cell_id").set_index("cell_id").source_id
f["first_due"] = f.cell_id.map(first_due)
f["reach"] = f.cell_id.map(reach)
in_reach = f.first_due.notna()
n_reach = f.reach[in_reach].map(len)
print(f"\nFires within {MINUTES} minutes of a station: {in_reach.sum():,} of {len(f):,}. "
      f"Stations reaching such a fire: median {n_reach.median():.0f}; only one: {(n_reach == 1).mean():.1%}")

g = f[in_reach & f.start.notna()].sort_values("start").reset_index(drop=True)
print(f"Fires checked (within station reach, discovery time known): {len(g):,}")

# ---------------------------------------------------------------------------
# 3. Busy stations at each fire's discovery
# ---------------------------------------------------------------------------
busy_ends = {
    f"containment (cap {CAP_HOURS} h)": g.start + pd.to_timedelta(g.hours.clip(0, CAP_HOURS).fillna(FALLBACK_HOURS), unit="h"),
    "fixed 2 h": g.start + pd.Timedelta(hours=2),
    "fixed 4 h": g.start + pd.Timedelta(hours=4),
}
rows = []
for label, end in busy_ends.items():
    first_busy = np.zeros(len(g), bool)
    no_free = np.zeros(len(g), bool)
    starts, ends = g.start.values, end.values
    for i in range(len(g)):
        # Earlier fires whose first-due station is still busy at this fire's discovery.
        # g is sorted by start, so only fires before i can be earlier.
        lo = np.searchsorted(starts, starts[i] - np.timedelta64(CAP_HOURS, "h"))
        earlier = np.arange(lo, i)
        active = earlier[(starts[earlier] < starts[i]) & (ends[earlier] > starts[i])]
        busy = set(g.first_due.values[active])
        first_busy[i] = g.first_due.values[i] in busy
        no_free[i] = first_busy[i] and g.reach.values[i] <= busy
    for period, years in PERIODS.items():
        p = g.start.dt.year.isin(list(years)).values
        large = (g.FIRE_SIZE >= LARGE_ACRES).values
        rows.append({"busy_until": label, "period": period, "fires_checked": int(p.sum()),
                     "first_due_busy": int(first_busy[p].sum()), "first_due_busy_share": first_busy[p].mean(),
                     "no_free_station": int(no_free[p].sum()), "no_free_station_share": no_free[p].mean(),
                     f"no_free_station_{LARGE_ACRES}ac": int((no_free & large)[p].sum()),
                     "no_free_station_per_season": no_free[p].sum() / len(years)})
result = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
result.to_csv(TABLES / f"experiment_busy_stations_{REGION}.csv", index=False)
print(f"\nBUSY STATIONS at each fire's discovery (wrote outputs/tables/experiment_busy_stations_{REGION}.csv):")
print(result.to_string(index=False, formatters={"first_due_busy_share": "{:.1%}".format,
                                                "no_free_station_share": "{:.2%}".format,
                                                "no_free_station_per_season": "{:.1f}".format}))
