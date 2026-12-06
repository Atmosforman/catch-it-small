"""Experiment 03: does escape weighting put engines nearer the fires that grow?

THIS IS AN EXPERIMENT, NOT A PIPELINE STEP
    It supports one team decision: whether step 11's plans should value each
    cell by the chance that a fire there grows large ("escape weighting"). It
    changes no pipeline file and no forecast. The team decides on the results.

THE IDEA
    Today a plan values a cell by the chance that a fire starts there, times
    the plan weight 1 + log(1 + homes). Escape weighting multiplies in one
    more number: the share of past fires near the cell that grew to
    LARGE_ACRES or more. The plan then aims at expected LARGE fires, not at
    all fires equally. That is the point of "Catch It Small".

WHY A SEPARATE, LONGER TEST
    The pipeline's test years (2019 to 2020) hold 55 fires of 10 acres or
    more, and only 6 of them start outside the reach of a fire station. So the
    pipeline backtest could show at most a few large fires either way. This
    experiment scores FIXED seasonal plans over nine seasons, 2012 to 2020.

WHY THIS IS A FAIR TEST (no plan sees the years it is scored on)
    - Every plan input comes from HISTORY_YEARS (1992 to 2011) only. Scoring
      starts in 2012.
    - The trained forecasts (logistic, LightGBM) are NOT used: they learned
      from 2012 to 2017 and cannot be scored on those years. So this tests
      escape weighting for a fixed plan. If it helps here, it multiplies a
      forecast plan the same way.
    - The pipeline's historical map (step 09) uses 2012 to 2017, so it is NOT
      used here either. This script builds its own map from 1992 to 2011 with
      the same formula as step 09.
    - All settings below were fixed before any result was seen. Do not tune
      them on these results.

THE POLICIES (all fixed seasonal plans, solved once, with the same optimizer
and the same plan weight as step 11)
    stations_only   no mobile engines. The floor.
    fire_map        risk = past fire rate near the cell (step 09's formula)
    escape_map      risk = past fire rate x escape share near the cell
                    (expected large fires)

THE ESCAPE SHARE OF A CELL
    Of the HISTORY_YEARS fires within MAP_RADIUS_KM of the cell, the share
    that reached LARGE_ACRES. Many cells have few fires nearby, so the share is
    pulled toward the region's share: (large + PRIOR_FIRES x region share) /
    (fires + PRIOR_FIRES). A cell with 20 fires nearby lands halfway between
    its own share and the region's.

WHAT IT REPORTS
    1. A history check: fires per season and the large-fire share in 1992 to
       2001 against 2002 to 2011. Fewer small fires reported in the older
       decade would push the escape shares up.
    2. Ranking: of the 2012 to 2020 fires, the share that started in the 10%
       of cells ranked highest by each map (no stations, no optimizer).
    3. The backtest: fires that started within 20 minutes of a station or a
       staged engine, for all fires, fires of 10+ acres and fires of 100+
       acres, by fleet size K and by period.
    4. escape_map minus fire_map, with 90% intervals from resampling the
       scored days (paired: the same days for both plans).

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/experiments/exp03_escape_weighting.py

    About 1 minute.

INPUTS
    data/interim/fpa_fod/FPA_FOD_20221014.sqlite   (step 05) all recorded wildfires, 1992 to 2020
    data/processed/grid.parquet                    (step 02) grid corner, to place fires in cells
    data/processed/cell_traits_pilot.parquet       (step 08) study cells, position and homes
    data/processed/drive_times_pilot.parquet       (step 10) minutes from each site and station to each cell
    data/processed/sites_pilot.parquet             (step 10) candidate staging sites

OUTPUTS
    outputs/tables/experiment_escape_history_pilot.csv    the history check
    outputs/tables/experiment_escape_ranking_pilot.csv    the ranking check
    outputs/tables/experiment_escape_backtest_pilot.csv   fires within reach, by policy, K and period
    outputs/tables/experiment_escape_vs_map_pilot.csv     escape_map minus fire_map, with intervals

LIMITS
    - A fire's final size depends partly on how fast engines reached it.
      Fires near stations stay small partly because of the response. The
      escape share mixes the land (fuel, slope, wind) with the past response.
    - Today's stations and roads are used for all years.
    - Fixed plans only. The daily forecast version can be scored only on 2019
      to 2020.
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Settings (fixed before any result was seen)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FPA_SQLITE = ROOT / "data" / "interim" / "fpa_fod" / "FPA_FOD_20221014.sqlite"
REGION = "pilot"
HISTORY_YEARS = range(1992, 2012)     # plan inputs: 1992 to 2011
SCORED_YEARS = range(2012, 2021)      # scored: 2012 to 2020 (the record ends in 2020)
PERIODS = {"2012-2020": SCORED_YEARS, "2012-2018": range(2012, 2019), "2019-2020": range(2019, 2021)}
SEASON_MONTHS = (6, 9)                # June to September, as in the pipeline
LARGE_ACRES = 10                      # the escape threshold (main)
VERY_LARGE_ACRES = 100                # reported as a second outcome only
MAP_RADIUS_KM = 10                    # as step 09's historical map
PRIOR_FIRES = 20                      # pull of the escape share toward the region share
MAIN_MINUTES = 20
FLEET_SIZES = (5, 8, 12, 20, 40)      # 8 = baseline, 12 = grounded upper, 20 and 40 = upside (step 11)
MAIN_K = 8
N_BOOTSTRAP = 1000
SEED = 15774
N_GRID_COLUMNS = 1386
RES = 1 / 24                          # gridMET cell size in degrees
EXPECTED_TEST_FIRES = 741             # step 08's count for 2019 to 2020, a cross-check

# ---------------------------------------------------------------------------
# 1. Study cells and recorded wildfires, 1992 to 2020, June to September
# ---------------------------------------------------------------------------
traits = pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet").set_index("cell_id").sort_index()
cell_ids = traits.index.values
n_cells = len(cell_ids)
cell_pos = pd.Series(np.arange(n_cells), index=cell_ids)
plan_weight = 1 + np.log1p(traits.housing_units_10km.values)     # step 11's main plan weight

grid = pd.read_parquet(PROCESSED / "grid.parquet")
corner = grid.iloc[0]
con = sqlite3.connect(f"file:{FPA_SQLITE}?mode=ro", uri=True)    # mode=ro: open read-only
fires = pd.read_sql("select FIRE_YEAR, DISCOVERY_DOY, LATITUDE, LONGITUDE, FIRE_SIZE from Fires where STATE = 'CA'", con)
con.close()
fires["date"] = pd.to_datetime(fires.FIRE_YEAR.astype(str) + "-01-01") + pd.to_timedelta(fires.DISCOVERY_DOY - 1, unit="D")
fires = fires[fires.date.dt.month.between(*SEASON_MONTHS)]
# Grid cell of each fire (same formula as steps 08 and 10b)
fires["cell_id"] = (np.rint(corner.iy + (corner.lat - fires.LATITUDE) / RES).astype(int) * N_GRID_COLUMNS
                    + np.rint(corner.ix + (fires.LONGITUDE - corner.lon) / RES).astype(int))
fires = fires[fires.cell_id.isin(cell_ids)].copy()
fires["large"] = fires.FIRE_SIZE >= LARGE_ACRES
fires["very_large"] = fires.FIRE_SIZE >= VERY_LARGE_ACRES
history = fires[fires.FIRE_YEAR.isin(HISTORY_YEARS)]
scored = fires[fires.FIRE_YEAR.isin(SCORED_YEARS)]
n_test = int(scored.FIRE_YEAR.isin([2019, 2020]).sum())
print(f"Study cells: {n_cells:,}. Summer wildfires in them: history {len(history):,} "
      f"({HISTORY_YEARS[0]}-{HISTORY_YEARS[-1]}), scored {len(scored):,} ({SCORED_YEARS[0]}-{SCORED_YEARS[-1]}). "
      f"2019-2020: {n_test} (step 08: {EXPECTED_TEST_FIRES})")
assert n_test == EXPECTED_TEST_FIRES, "the fires do not match the pipeline's recorded label"
assert history.FIRE_YEAR.max() < SCORED_YEARS[0], "plan inputs leak into the scored years"

# ---------------------------------------------------------------------------
# 2. History check: did the record change between the two history decades?
# ---------------------------------------------------------------------------
decade = pd.cut(fires.FIRE_YEAR, [1991, 2001, 2011, 2020], labels=["1992-2001", "2002-2011", "2012-2020"])
check = fires.groupby(decade, observed=True).agg(fires=("large", "size"), large=("large", "sum"),
                                                 very_large=("very_large", "sum"))
check["seasons"] = [10, 10, 9]
check["fires_per_season"] = check.fires / check.seasons
check["large_share"] = check.large / check.fires
check["very_large_share"] = check.very_large / check.fires
TABLES.mkdir(parents=True, exist_ok=True)
check.to_csv(TABLES / f"experiment_escape_history_{REGION}.csv", index_label="years")
print(f"\nHISTORY CHECK (wrote outputs/tables/experiment_escape_history_{REGION}.csv):")
print(check.to_string(formatters={"fires_per_season": "{:.0f}".format, "large_share": "{:.1%}".format,
                                  "very_large_share": "{:.1%}".format}))

# ---------------------------------------------------------------------------
# 3. The two maps, from history only
# ---------------------------------------------------------------------------
per_cell = history.groupby("cell_id").agg(n=("large", "size"), large=("large", "sum")).reindex(cell_ids, fill_value=0)
near = cKDTree(traits[["x_m", "y_m"]].values).query_ball_point(traits[["x_m", "y_m"]].values, r=MAP_RADIUS_KM * 1000)
fires_near = np.array([per_cell.n.values[i].sum() for i in near], float)
large_near = np.array([per_cell.large.values[i].sum() for i in near], float)
season_days = (pd.Timestamp("2001-09-30") - pd.Timestamp("2001-06-01")).days + 1
days_near = np.array([len(i) for i in near], float) * len(HISTORY_YEARS) * season_days
base_rate = len(history) / (n_cells * len(HISTORY_YEARS) * season_days)
fire_rate = (fires_near + 1) / (days_near + 1 / base_rate)                    # step 09's formula
region_share = history.large.mean()
escape_share = (large_near + PRIOR_FIRES * region_share) / (fires_near + PRIOR_FIRES)
maps = {"fire_map": fire_rate, "escape_map": fire_rate * escape_share}
print(f"\nEscape share: region {region_share:.1%}; cells from {escape_share.min():.1%} to {escape_share.max():.1%} "
      f"(median fires within {MAP_RADIUS_KM} km: {np.median(fires_near):.0f})")

# ---------------------------------------------------------------------------
# 4. Ranking check: share of scored fires in each map's top 10% of cells
# ---------------------------------------------------------------------------
rows = []
top_n = int(np.ceil(n_cells * 0.10))
for name, score in maps.items():
    top = set(cell_ids[np.argsort(-score)[:top_n]])
    in_top = scored.cell_id.isin(top)
    rows.append({"map": name, "all_fires_in_top10": in_top.mean(),
                 f"fires_{LARGE_ACRES}ac_in_top10": in_top[scored.large].mean(),
                 f"fires_{VERY_LARGE_ACRES}ac_in_top10": in_top[scored.very_large].mean()})
ranking = pd.DataFrame(rows)
ranking.to_csv(TABLES / f"experiment_escape_ranking_{REGION}.csv", index=False)
print(f"\nRANKING, {SCORED_YEARS[0]}-{SCORED_YEARS[-1]}: share of fires in each map's top 10% of cells "
      f"(no stations, no optimizer; wrote outputs/tables/experiment_escape_ranking_{REGION}.csv):")
print(ranking.to_string(index=False, float_format="{:.1%}".format))

# ---------------------------------------------------------------------------
# 5. Coverage and the staging model (the same model as step 11)
# ---------------------------------------------------------------------------
times = pd.read_parquet(PROCESSED / f"drive_times_{REGION}.parquet")
times = times[times.cell_id.isin(cell_ids) & (times.road_minutes <= MAIN_MINUTES)]
sites = pd.read_parquet(PROCESSED / f"sites_{REGION}.parquet")
site_pos = pd.Series(np.arange(len(sites)), index=sites.source_id.values)
fixed = np.zeros(n_cells, bool)                                               # f_i: a station reaches the cell
fixed[cell_pos[times[times.source_type == "station"].cell_id.unique()].values] = True
si = times[times.source_type == "site"]
reach = csr_matrix((np.ones(len(si)), (cell_pos[si.cell_id].values, site_pos[si.source_id].values)),
                   shape=(n_cells, len(sites)))                               # a_ij
open_cells = np.flatnonzero(~fixed & (reach.sum(axis=1).A1 > 0))
a = reach[open_cells]
useful = np.flatnonzero(a.sum(axis=0).A1 > 0)
a = a[:, useful]


def solve(risk, k):
    """Staged sites that cover the most risk with k engines (maximal covering, solved exactly)."""
    r = risk[open_cells]
    n_y, n_x = a.shape
    cost = np.r_[np.zeros(n_x), -r / r.sum()]
    link = hstack([-a, eye(n_y)])                                             # y_i <= sum_j a_ij x_j
    budget = csr_matrix(np.r_[np.ones(n_x), np.zeros(n_y)])                   # sum_j x_j <= k
    result = milp(cost, integrality=np.r_[np.ones(n_x), np.zeros(n_y)], bounds=Bounds(0, 1),
                  constraints=LinearConstraint(vstack([link, budget]), -np.inf, np.r_[np.zeros(n_y), k]))
    assert result.success, f"the solver failed: {result.message}"
    return useful[result.x[:n_x] > 0.5]


def covered(staged):
    """True for every cell within reach of a station or a staged engine."""
    out = fixed.copy()
    if len(staged):
        out |= reach[:, staged].sum(axis=1).A1 > 0
    return out


# ---------------------------------------------------------------------------
# 6. Backtest of the fixed plans, 2012 to 2020
# ---------------------------------------------------------------------------
# One row per scored day; fires within reach are summed per day so the days
# can be resampled.
all_days = pd.DatetimeIndex(sorted({d for y in SCORED_YEARS
                                    for d in pd.date_range(f"{y}-06-01", f"{y}-09-30")}))
day_pos = pd.Series(np.arange(len(all_days)), index=all_days)
outcomes = {"all_fires": np.ones(len(scored), bool), f"fires_{LARGE_ACRES}ac": scored.large.values,
            f"fires_{VERY_LARGE_ACRES}ac": scored.very_large.values}
fire_day = day_pos[scored.date.values].values
fire_cell = cell_pos[scored.cell_id.values].values


def per_day_hits(cov):
    """For each outcome: fires within reach on each scored day."""
    within = cov[fire_cell]
    return {name: np.bincount(fire_day[mask & within], minlength=len(all_days)) for name, mask in outcomes.items()}


totals = {name: np.bincount(fire_day[mask], minlength=len(all_days)) for name, mask in outcomes.items()}
period_days = {p: np.flatnonzero(all_days.year.isin(list(years))) for p, years in PERIODS.items()}
hits = {("stations_only", 0): per_day_hits(fixed)}
for k in FLEET_SIZES:
    for name, score in maps.items():
        hits[(name, k)] = per_day_hits(covered(solve(score * plan_weight, k)))
    print(f"    solved K = {k}", flush=True)

rows = []
for (policy, k), h in hits.items():
    for period, idx in period_days.items():
        row = {"policy": policy, "K": k, "period": period}
        for name in outcomes:
            row[f"{name}_total"] = int(totals[name][idx].sum())
            row[f"{name}_within_reach"] = int(h[name][idx].sum())
        rows.append(row)
backtest = pd.DataFrame(rows)
backtest.to_csv(TABLES / f"experiment_escape_backtest_{REGION}.csv", index=False)

# Paired comparison: escape_map minus fire_map, the same resampled days for both
rng = np.random.default_rng(SEED)
rows = []
for period, idx in period_days.items():
    draws = idx[rng.integers(0, len(idx), size=(N_BOOTSTRAP, len(idx)))]
    for k in FLEET_SIZES:
        for name in outcomes:
            new, old = hits[("escape_map", k)][name], hits[("fire_map", k)][name]
            diff = new[draws].sum(axis=1) - old[draws].sum(axis=1)
            rows.append({"period": period, "K": k, "outcome": name, "total": int(totals[name][idx].sum()),
                         "stations_only": int(hits[("stations_only", 0)][name][idx].sum()),
                         "fire_map": int(old[idx].sum()), "escape_map": int(new[idx].sum()),
                         "difference": int(new[idx].sum() - old[idx].sum()),
                         "difference_low": np.quantile(diff, 0.05), "difference_high": np.quantile(diff, 0.95),
                         "share_of_resamples_escape_better": (diff > 0).mean()})
versus = pd.DataFrame(rows)
versus.to_csv(TABLES / f"experiment_escape_vs_map_{REGION}.csv", index=False)

print(f"\nBACKTEST of fixed plans, {MAIN_MINUTES} minutes, road times, plan weight 1 + log(1 + homes): "
      f"escape_map minus fire_map, 90% interval paired by day "
      f"(wrote outputs/tables/experiment_escape_backtest_{REGION}.csv and experiment_escape_vs_map_{REGION}.csv):")
for period in PERIODS:
    print(f"\n  {period}:")
    part = versus[versus.period == period].drop(columns="period")
    print(part.to_string(index=False, float_format=lambda v: f"{v:.2f}" if v < 1 else f"{v:.0f}"))
