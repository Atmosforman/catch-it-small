"""Step 13: one plan per summer against a new plan every day.

WHAT THIS SCRIPT DOES
    Step 11 replays the test summers (2019 and 2020) with a NEW plan every
    morning. This step asks whether ONE plan for the whole summer does as well,
    and which seasonal plans CAL FIRE could actually build before the summer
    starts. It uses step 11's staging model unchanged: 42 engines, a 20-minute
    response, road drive times and the plan weight 1 + log(1 + homes).

    It compares these policies (one row each in the main table):

      policy                          built before   what sets the risk of each cell
                                      the summer?
      stations_only                   yes            no engines (the floor)
      historical_map                  yes            past fire rate, 2012-2017 (step 11's fixed plan)
      map_rebuilt_each_year           yes            past fire rate, every summer before the plan year
      lightgbm_last_summer            yes            LightGBM forecasts of the summer before, summed
      lightgbm_spring_typical_weather yes            LightGBM run in spring with TYPICAL weather (main)
      lightgbm_spring_weather_years   yes            LightGBM run in spring with each earlier summer's
                                                     weather, predictions averaged (cross-check)
      lightgbm_daily                  each morning   that day's LightGBM forecast (step 11's main policy)
      lightgbm_same_summer            NO: hindsight  LightGBM forecasts of the same summer, summed
      perfect                         NO: hindsight  the day's real fires (the ceiling)

    "Same summer" needs every day's forecast, and each forecast uses the
    previous day's weather. So that plan can only be built after the summer
    ends. It is a benchmark, not a plan CAL FIRE could deploy.

THE SPRING LIGHTGBM PLAN (the plan the report recommends)
    For plan year Y it uses only what is known before June 1 of Y:
      - every non-weather feature of Y's rows: calendar, cell traits,
        recreation places and past fires (step 08 counts past fires from
        earlier seasons only);
      - "typical weather" in place of Y's real weather, for the 20 weather
        columns (11 prior-day values and 9 recent-weather means).
    Two definitions of typical weather, both fixed before the first run
    (2026-12-08):
      MAIN    for each cell and each summer day, the mean of each weather column
              over every summer before Y (2012-2018 for 2019, 2012-2019 for 2020).
      CHECK   predict Y once with each earlier summer's real weather, then
              average the predictions.
    It sums each cell's predicted risk over the summer and solves the staging
    model once per summer.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/13_seasonal_plans.py
    Run steps 08, 09, 10 and 11 for the main run first (recorded stage2
    statewide). About 10 minutes on the laptop; peak memory about 6 GB.

INPUTS
    data/processed/features_statewide.parquet                         (step 08) feature table
    data/processed/models/lightgbm_statewide_recorded_stage2.txt      (step 09) the trained model
    data/processed/predictions_statewide_recorded_stage2.parquet      (step 09) labels and daily forecasts
    data/processed/cell_traits_statewide.parquet                      (step 08) homes and cell positions
    data/processed/drive_times_statewide.parquet                      (step 10) drive times
    data/processed/sites_statewide.parquet                            (step 10) candidate sites
    outputs/tables/backtest_statewide_recorded_stage2.csv             (step 11) to check the daily result

OUTPUTS (<run> = statewide_recorded_stage2)
    outputs/tables/seasonal_plans_<run>.csv              one row per policy: fires within reach and
                                                         the difference from daily plans, with intervals
    outputs/tables/seasonal_plans_by_weather_year_<run>.csv
                                                         the spring plan built from ONE earlier summer's
                                                         weather at a time (how much the weather matters)
    outputs/tables/seasonal_plan_sites_<run>.csv         the 42 sites of each seasonal plan, by year
    outputs/tables/daily_plan_stability_<run>.csv        for each site, the share of test days on which
                                                         the daily LightGBM plan put an engine there

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. Step 11's staging model is copied here, not imported: step 11 runs its
       whole backtest when it is loaded. The script checks that its daily
       LightGBM and perfect-foresight results equal step 11's table.
    2. INTERVALS, one method for every row: resample the 244 test days with
       replacement 1,000 times (seed 15774, the same draws as step 11). For
       each resample, the difference in the SHARE of fires within reach
       between a policy and the daily plans, times the 2,538 test fires. This
       is step 11's method for its comparison with the map, shown in fires.
       The 90 percent interval is the middle 90 percent of the resamples.
    3. The rebuilt map uses step 09's formula: fire events within 10 km of a
       cell over its cell-days, pulled toward the base rate.
    4. The spring plan keeps the plan year's own calendar (day of year, day of
       week): the calendar is known in advance.
    5. "Same summer" and "perfect" are hindsight. They are reported as
       benchmarks only.

KNOWN LIMITS
    - Two test summers. The 90 percent intervals on a difference are about
      12 fires either side, so only gaps larger than that are clear.
    - The two definitions of typical weather give different totals. The cause
      is a few close site choices in 2020 (see the by-weather-year table).
"""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
RUN = "statewide_recorded_stage2"          # the report's main run
K = 42                                     # all of CAL FIRE's surge engines (step 11, method choice 10)
RESPONSE_MINUTES = 20                      # the project's response time
MAP_RADIUS_KM = 10                         # neighborhood of the historical map (step 09)
N_BOOTSTRAP = 1000                         # resamples of test days (step 11)
SEED = 15774                               # step 11's seed, so the resampled days are the same
TEST_YEARS = (2019, 2020)
FIRST_YEAR = 2012

# Feature lists copied from src/09_train_model.py (the stage2 feature set, 44 features).
WEATHER = ["vs_prev", "wind_dir_sin_prev", "wind_dir_cos_prev", "tmmx_prev", "rmin_prev", "vpd_prev",
           "pr_prev", "fm100_prev", "fm1000_prev", "erc_prev", "bi_prev"]
RECENT_WEATHER = [f"{v}_mean{k}d" for v in ("erc", "vpd", "tmmx", "vs") for k in (3, 7)] + ["days_since_rain"]
CALENDAR = ["day_of_year", "day_of_week"]
TRAITS = ["sra_frac", "fuel_grass", "fuel_grass_shrub", "fuel_shrub", "fuel_timber_understory",
          "fuel_timber_litter", "fuel_urban", "fuel_agriculture", "fuel_water_snow_barren",
          "housing_units", "housing_units_10km", "population", "road_dist_km", "major_road_dist_km", "road_km"]
RECREATION = ["camp_sites_10km", "picnic_fire_10km", "trailheads_10km", "boat_launches_10km", "camp_site_dist_km"]
PAST_FIRES = ["past_fires_cell", "past_fires_10km"]
FEATURES = WEATHER + RECENT_WEATHER + CALENDAR + TRAITS + RECREATION + PAST_FIRES
WEATHER_COLUMNS = WEATHER + RECENT_WEATHER          # the 20 columns the spring plan replaces
assert len(FEATURES) == 44 and len(WEATHER_COLUMNS) == 20

# ---------------------------------------------------------------------------
# 1. Read the forecasts, the cells and the test days
# ---------------------------------------------------------------------------
pred = pd.read_parquet(PROCESSED / f"predictions_{RUN}.parquet")
print(f"Read predictions_{RUN}: {len(pred):,} rows")
test = pred[pred.split == "test"]
traits = pd.read_parquet(PROCESSED / "cell_traits_statewide.parquet").set_index("cell_id")
cell_ids = np.sort(traits.index.values)
days = np.sort(test.date.unique())
n_cells, n_days = len(cell_ids), len(days)
day_year = pd.DatetimeIndex(days).year.values
weight = 1 + np.log1p(traits.loc[cell_ids, "housing_units_10km"].values)   # step 11's plan weight


def day_by_cell(rows, column, row_days):
    """One column of some rows as a table: one row per day, one column per cell."""
    return rows.pivot(index="date", columns="cell_id", values=column).loc[row_days, cell_ids].values.astype(float)


events = day_by_cell(test, "n_events", days)                 # real fire events: the outcome
lightgbm_daily_risk = day_by_cell(test, "p_lightgbm", days)  # step 09's daily forecasts
print(f"Test days: {n_days}. Cells: {n_cells:,}. Fire events: {int(events.sum()):,}")

# ---------------------------------------------------------------------------
# 2. The staging model (copied from step 11, method choice 1)
# ---------------------------------------------------------------------------
times = pd.read_parquet(PROCESSED / "drive_times_statewide.parquet")
times = times[times.cell_id.isin(cell_ids)]
sites = pd.read_parquet(PROCESSED / "sites_statewide.parquet")
site_ids = sites.source_id.values
cell_pos = pd.Series(np.arange(n_cells), index=cell_ids)
site_pos = pd.Series(np.arange(len(site_ids)), index=site_ids)
within = times[times.road_minutes <= RESPONSE_MINUTES]
station_rows = within[within.source_type == "station"]
site_rows = within[within.source_type == "site"]
station_reach = np.zeros(n_cells, bool)                                   # f_i: a station reaches cell i
station_reach[cell_pos[station_rows.cell_id.unique()].values] = True
site_reach = csr_matrix((np.ones(len(site_rows)), (cell_pos[site_rows.cell_id].values,
                                                   site_pos[site_rows.source_id].values)),
                        shape=(n_cells, len(site_ids)))                  # a_ij: site j reaches cell i
# The solver only needs cells that no station reaches but some site does.
open_cells = np.flatnonzero(~station_reach & (site_reach.sum(axis=1).A1 > 0))
open_reach = site_reach[open_cells]
useful_sites = np.flatnonzero(open_reach.sum(axis=0).A1 > 0)
open_reach = open_reach[:, useful_sites]
print(f"Drive-time pairs within {RESPONSE_MINUTES} minutes: {len(within):,}. "
      f"Cells no station reaches but a site can: {len(open_cells):,}. Useful sites: {len(useful_sites):,}")


def solve(risk):
    """Return the K sites (positions in site_ids) that cover the most weighted risk.

    risk is one value per cell, already multiplied by the plan weight. This is
    step 11's maximal covering model, solved exactly with HiGHS.
    """
    r = risk[open_cells]
    if r.sum() <= 0:
        # Nothing to cover beyond the stations (a perfect-foresight day whose
        # fires all start near a station). Step 11 stages no engine then.
        return np.array([], dtype=int)
    n_y, n_x = open_reach.shape
    # Variables: first x_j (sites), then y_i (cells). SciPy minimizes, so the
    # objective is minus the covered risk, scaled to sum to 1.
    cost = np.r_[np.zeros(n_x), -r / r.sum()]
    link = hstack([-open_reach, eye(n_y)])                        # y_i - sum_j a_ij x_j <= 0
    budget = csr_matrix(np.r_[np.ones(n_x), np.zeros(n_y)])       # sum_j x_j <= K
    result = milp(cost, integrality=np.r_[np.ones(n_x), np.zeros(n_y)], bounds=Bounds(0, 1),
                  constraints=LinearConstraint(vstack([link, budget]), -np.inf, np.r_[np.zeros(n_y), K]))
    assert result.success, f"the solver failed: {result.message}"
    return useful_sites[result.x[:n_x] > 0.5]


def covered(staged):
    """True for every cell within reach of a station or a staged engine."""
    out = station_reach.copy()
    if len(staged):
        out |= site_reach[:, staged].sum(axis=1).A1 > 0
    return out


def replay_daily(daily_risk):
    """A new plan every test day. Returns fires within reach per day and the daily plans."""
    hits, plans = np.zeros(n_days), []
    for d in range(n_days):
        staged = solve(daily_risk[d] * weight)
        hits[d] = events[d][covered(staged)].sum()
        plans.append(staged)
    return hits, plans


def replay_seasonal(risk_for_year):
    """One plan per test summer. risk_for_year(year) gives each cell's summer risk.

    Returns fires within reach per day and the plan (site positions) of each year.
    """
    hits, plans = np.zeros(n_days), {}
    for year in TEST_YEARS:
        staged = solve(risk_for_year(year) * weight)
        plans[year] = staged
        reach = covered(staged)
        for d in np.flatnonzero(day_year == year):
            hits[d] = events[d][reach].sum()
    return hits, plans

# ---------------------------------------------------------------------------
# 3. The risk input of each seasonal plan
# ---------------------------------------------------------------------------
# Historical map, 2012-2017: step 09's own column, the same for every day.
fixed_map = day_by_cell(test, "p_historical_map", days)[0]

# Map rebuilt each year (method choice 3): step 09's formula on every summer
# before the plan year.
cell_xy = traits.loc[cell_ids, ["x_m", "y_m"]].values
neighbors = cKDTree(cell_xy).query_ball_point(cell_xy, r=MAP_RADIUS_KM * 1000)


def map_through(plan_year):
    """Each cell's smoothed past fire rate from every summer before plan_year."""
    history = pred[pred.year < plan_year]
    fires = history.groupby("cell_id").n_events.sum().reindex(cell_ids).fillna(0).values
    cell_days = history.groupby("cell_id").size().reindex(cell_ids).fillna(0).values
    base_rate = (history.label > 0).mean()
    # "+1" and "+ 1 / base rate" pull cells with little history toward the
    # base rate, as in step 09, so no cell gets exactly zero.
    return np.array([(fires[i].sum() + 1) / (cell_days[i].sum() + 1 / base_rate) for i in neighbors])


# Last summer's LightGBM: 2018 (validation year) for 2019, 2019 for 2020.
validation = pred[pred.split == "validation"]
validation_days = np.sort(validation.date.unique())
lightgbm_2018_total = day_by_cell(validation, "p_lightgbm", validation_days).sum(axis=0)


def last_summer(plan_year):
    """LightGBM forecasts of the summer before plan_year, summed per cell."""
    if plan_year == 2019:
        return lightgbm_2018_total
    return lightgbm_daily_risk[day_year == plan_year - 1].sum(axis=0)


def same_summer(plan_year):
    """HINDSIGHT: LightGBM forecasts of plan_year itself, summed per cell."""
    return lightgbm_daily_risk[day_year == plan_year].sum(axis=0)


# The spring LightGBM plan needs the feature table and the trained model.
booster = lgb.Booster(model_file=str(PROCESSED / "models" / f"lightgbm_{RUN}.txt"))
assert booster.feature_name() == FEATURES, "the model's features differ from the stage2 list"
features = pd.read_parquet(PROCESSED / "features_statewide.parquet", columns=["cell_id", "date", "year"] + FEATURES)
features = features[features.year.between(FIRST_YEAR, TEST_YEARS[1])]
features = features.sort_values(["year", "date", "cell_id"]).reset_index(drop=True)
features[FEATURES] = features[FEATURES].astype("float32")             # halves the memory
print(f"Read features_statewide: {len(features):,} rows, {FIRST_YEAR}-{TEST_YEARS[1]}")
# Every summer has the same 122 days x 7,221 cells, in the same order after the
# sort. So row k of one year is the same cell on the same summer day as row k
# of any other year. That lets one year's weather replace another's.
rows_of_year = {y: np.flatnonzero(features.year.values == y) for y in range(FIRST_YEAR, TEST_YEARS[1] + 1)}
first_year_cells = features.cell_id.values[rows_of_year[FIRST_YEAR]]
for y, rows in rows_of_year.items():
    assert len(rows) == len(first_year_cells) and (features.cell_id.values[rows] == first_year_cells).all(), \
        f"{y}: rows do not line up with {FIRST_YEAR}"
assert set(features.cell_id.unique()) == set(cell_ids)

# Check: the saved model must give step 09's forecasts for real test rows.
sample = features.iloc[rows_of_year[2019][:200_000]]
check = sample[["cell_id", "date"]].merge(test[["cell_id", "date", "p_lightgbm"]], on=["cell_id", "date"], how="left")
gap = np.abs(booster.predict(sample[FEATURES]) - check.p_lightgbm.values).max()
assert gap < 1e-5, f"the saved model does not reproduce step 09's forecasts (largest gap {gap})"
print(f"Saved model reproduces step 09's forecasts (largest gap {gap:.1e})")


def summed_by_cell(values, plan_year):
    """Sum one value per row of plan_year over the summer, one total per cell."""
    return pd.Series(values).groupby(features.cell_id.values[rows_of_year[plan_year]]).sum().reindex(cell_ids).values


def spring_inputs(plan_year):
    """The plan year's rows with every non-weather feature as known before June 1."""
    return features.iloc[rows_of_year[plan_year]][FEATURES].reset_index(drop=True)


def spring_typical_weather(plan_year):
    """MAIN spring plan: weather columns = their mean over every earlier summer."""
    X = spring_inputs(plan_year)
    earlier = range(FIRST_YEAR, plan_year)
    X[WEATHER_COLUMNS] = np.mean([features[WEATHER_COLUMNS].values[rows_of_year[w]] for w in earlier], axis=0)
    return summed_by_cell(booster.predict(X), plan_year)


def spring_one_weather_year(plan_year, weather_year):
    """The plan year's summer risk if its weather were weather_year's real weather."""
    X = spring_inputs(plan_year)
    X[WEATHER_COLUMNS] = features[WEATHER_COLUMNS].values[rows_of_year[weather_year]]
    return summed_by_cell(booster.predict(X), plan_year)


one_year_risk = {(y, w): spring_one_weather_year(y, w) for y in TEST_YEARS for w in range(FIRST_YEAR, y)}
print(f"Spring forecasts built: {len(one_year_risk)} plan year x weather year pairs")


def spring_weather_years(plan_year):
    """CHECK spring plan: the average of the plan year's risk over every earlier summer's weather."""
    return np.mean([one_year_risk[(plan_year, w)] for w in range(FIRST_YEAR, plan_year)], axis=0)

# ---------------------------------------------------------------------------
# 4. Replay every policy
# ---------------------------------------------------------------------------
print("Replaying the policies...", flush=True)
hits, seasonal_plans = {}, {}
hits["stations_only"] = np.array([events[d][station_reach].sum() for d in range(n_days)])
hits["lightgbm_daily"], daily_plans = replay_daily(lightgbm_daily_risk)
hits["perfect"], _ = replay_daily(events)
seasonal_policies = {
    "historical_map": lambda y: fixed_map,
    "map_rebuilt_each_year": map_through,
    "lightgbm_last_summer": last_summer,
    "lightgbm_spring_typical_weather": spring_typical_weather,
    "lightgbm_spring_weather_years": spring_weather_years,
    "lightgbm_same_summer": same_summer,
}
for name, risk_for_year in seasonal_policies.items():
    hits[name], seasonal_plans[name] = replay_seasonal(risk_for_year)
    print(f"    {name}: {int(hits[name].sum()):,} fires within reach", flush=True)

# Method choice 1: the daily and perfect results must equal step 11's table.
step11 = pd.read_csv(TABLES / f"backtest_{RUN}.csv")
step11 = step11[(step11.response_minutes == RESPONSE_MINUTES) & (step11.drive_time == "road")
                & (step11.plan_weight == "log_homes") & (step11.K.isin([0, K]))]
for ours, theirs in (("lightgbm_daily", "lightgbm"), ("perfect", "perfect"), ("stations_only", "stations_only"),
                     ("historical_map", "historical_map")):
    expected = int(step11[step11.policy == theirs].within_reach.iloc[0])
    assert int(hits[ours].sum()) == expected, f"{ours}: {int(hits[ours].sum())} here, {expected} in step 11"
print("Daily, perfect, stations-only and map results equal step 11's table")

# ---------------------------------------------------------------------------
# 5. Paired intervals against the daily plans (method choice 2)
# ---------------------------------------------------------------------------
draws = np.random.default_rng(SEED).integers(0, n_days, size=(N_BOOTSTRAP, n_days))   # step 11's draws
total_per_day = events.sum(axis=1)
total_fires = total_per_day.sum()


def difference_interval(a, b):
    """Fires a reaches minus fires b reaches, with a 90 percent interval paired by day.

    Each resample's difference in the SHARE of fires within reach, times all
    test fires (step 11's method, shown in fires). Also returns the share of
    resamples in which a reaches more.
    """
    diff = (a[draws].sum(axis=1) - b[draws].sum(axis=1)) / total_per_day[draws].sum(axis=1) * total_fires
    return a.sum() - b.sum(), np.quantile(diff, 0.05), np.quantile(diff, 0.95), (diff > 0).mean()


DESCRIPTIONS = {
    "stations_only": ("no", "yes", "No engines: fire stations only"),
    "historical_map": ("no", "yes", "Past fire rate 2012-2017, one plan for both summers"),
    "map_rebuilt_each_year": ("no", "yes", "Past fire rate of every earlier summer, rebuilt each spring"),
    "lightgbm_last_summer": ("yes", "yes", "LightGBM forecasts of the previous summer, summed"),
    "lightgbm_spring_typical_weather": ("yes", "yes", "LightGBM in spring with typical (mean) weather: MAIN"),
    "lightgbm_spring_weather_years": ("yes", "yes", "LightGBM in spring, averaged over earlier summers' weather: CHECK"),
    "lightgbm_daily": ("yes", "each morning", "LightGBM, a new plan every day (step 11)"),
    "lightgbm_same_summer": ("yes", "no: hindsight", "LightGBM forecasts of the same summer, summed"),
    "perfect": ("no", "no: hindsight", "The day's real fires (ceiling)"),
}
rows = []
for name, (uses_lightgbm, built_before, description) in DESCRIPTIONS.items():
    h = hits[name]
    diff, low, high, better = difference_interval(h, hits["lightgbm_daily"])
    diff_map, low_map, high_map, _ = difference_interval(h, hits["map_rebuilt_each_year"])
    rows.append({"policy": name, "description": description, "uses_lightgbm": uses_lightgbm,
                 "built_before_summer": built_before, "K": 0 if name == "stations_only" else K,
                 "fires_2019": int(h[day_year == 2019].sum()), "fires_2020": int(h[day_year == 2020].sum()),
                 "fire_events": int(total_fires), "within_reach": int(h.sum()), "share_within_reach": h.sum() / total_fires,
                 "more_than_stations_only": int(h.sum() - hits["stations_only"].sum()),
                 "difference_vs_daily": int(diff), "difference_vs_daily_low": low, "difference_vs_daily_high": high,
                 "share_of_resamples_better_than_daily": better,
                 "difference_vs_rebuilt_map": int(diff_map), "difference_vs_rebuilt_map_low": low_map,
                 "difference_vs_rebuilt_map_high": high_map})
summary = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
summary.to_csv(TABLES / f"seasonal_plans_{RUN}.csv", index=False)
print(f"\nWrote outputs/tables/seasonal_plans_{RUN}.csv: {len(summary)} rows")
print(summary[["policy", "built_before_summer", "within_reach", "more_than_stations_only", "difference_vs_daily",
               "difference_vs_daily_low", "difference_vs_daily_high"]].to_string(index=False, float_format=lambda x: f"{x:+.0f}"))

# ---------------------------------------------------------------------------
# 6. How much the weather matters: the spring plan from ONE earlier summer's weather
# ---------------------------------------------------------------------------
same_summer_sites = {y: set(seasonal_plans["lightgbm_same_summer"][y]) for y in TEST_YEARS}
by_weather = []
for year in TEST_YEARS:
    year_days = np.flatnonzero(day_year == year)
    hindsight_risk = same_summer(year)
    candidates = [(str(w), one_year_risk[(year, w)]) for w in range(FIRST_YEAR, year)]
    candidates += [("mean weather (MAIN)", spring_typical_weather(year)),
                   ("average over years (CHECK)", spring_weather_years(year))]
    for weather, risk in candidates:
        staged = solve(risk * weight)
        reach = covered(staged)
        by_weather.append({"plan_year": year, "weather": weather,
                           "fires_within_reach": int(sum(events[d][reach].sum() for d in year_days)),
                           "fires_in_year": int(events[year_days].sum()),
                           "sites_shared_with_same_summer_plan": len(set(staged) & same_summer_sites[year]),
                           # Rank agreement with the hindsight plan's risk, on the cells the plan decides.
                           "rank_correlation_with_same_summer": spearmanr(risk[open_cells], hindsight_risk[open_cells])[0]})
by_weather = pd.DataFrame(by_weather)
by_weather.to_csv(TABLES / f"seasonal_plans_by_weather_year_{RUN}.csv", index=False)
print(f"\nWrote outputs/tables/seasonal_plans_by_weather_year_{RUN}.csv: {len(by_weather)} rows")
print(by_weather.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ---------------------------------------------------------------------------
# 7. The sites of each seasonal plan, and how stable the daily plans are
# ---------------------------------------------------------------------------
site_rows_out = [{"policy": name, "plan_year": year, "source_id": site_ids[j],
                  "lat": sites.lat.values[j], "lon": sites.lon.values[j]}
                 for name, plans in seasonal_plans.items() for year, staged in plans.items() for j in staged]
pd.DataFrame(site_rows_out).to_csv(TABLES / f"seasonal_plan_sites_{RUN}.csv", index=False)
print(f"\nWrote outputs/tables/seasonal_plan_sites_{RUN}.csv: {len(site_rows_out)} rows")

days_used = pd.Series(np.concatenate(daily_plans)).value_counts()
stability = pd.DataFrame({"source_id": site_ids[days_used.index.values], "days_with_engine": days_used.values,
                          "share_of_test_days": days_used.values / n_days})
stability.to_csv(TABLES / f"daily_plan_stability_{RUN}.csv", index=False)
print(f"Wrote outputs/tables/daily_plan_stability_{RUN}.csv: {len(stability)} rows")
print(f"Daily LightGBM plans: {len(stability)} different sites used. "
      f"Sites with an engine on all {n_days} days: {(stability.days_with_engine == n_days).sum()}. "
      f"On at least 90% of days: {(stability.share_of_test_days >= 0.9).sum()}. "
      f"Different daily plans: {len({tuple(sorted(p)) for p in daily_plans})}")
