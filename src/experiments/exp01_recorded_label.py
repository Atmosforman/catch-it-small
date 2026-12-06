"""Experiment 01: would official wildfire records give a stronger forecast than the satellite label?

THIS IS AN EXPERIMENT, NOT A PIPELINE STEP
    It changes no pipeline file. It exists to inform one team decision:
    docs/Decision - Forecast Signal Options.md. Read that document first.

THE QUESTION
    The pilot forecast (step 09) is weak. Two causes are possible:
      (a) the FEATURES carry little signal, or
      (b) the LABEL is the problem: the satellite sees few fires, and the
          pilot region has only 370 satellite fire events in 14 years.
    This experiment separates the two. It keeps the features and the model
    fixed and swaps only the label. The second label is the USFS wildfire
    record (FPA FOD), which step 05 already prepared. It has about 12 times
    as many fire events in the pilot region, but it ends in 2020.

WHAT IT DOES
    Part 1, forecast. It trains the same LightGBM model on several labels and
    scores each on later years:
      A1  satellite label                         train 2012-2017, test 2019-2020
      A2  recorded wildfires, all                 same years
      A3  recorded wildfires, human cause         same years
      A4  recorded wildfires, natural cause (lightning)   same years
      A5  recorded wildfires of 10 acres or more  same years
      B   recorded wildfires, fewer training years (does more data help?)
      C   train on recorded wildfires 2012-2019, score on the SATELLITE events
          of 2024-2025 (do the two labels describe the same fires?)
    Part 2, staging. It replays 2019-2020 with the step 11 staging model and
    the A2 forecast, and counts recorded wildfires within reach.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/experiments/exp01_recorded_label.py

INPUTS
    data/processed/features_pilot.parquet        (step 08)
    data/processed/cell_traits_pilot.parquet     (step 08)
    data/interim/fpa_fod_ca_matched.parquet      (step 05) recorded wildfires with their grid cell
    data/processed/drive_times_pilot.parquet, sites_pilot.parquet   (step 10)

OUTPUTS
    outputs/tables/experiment_label_forecast_pilot.csv
    outputs/tables/experiment_label_staging_pilot.csv
    outputs/tables/experiment_label_reach_pilot.csv

HOW TO READ THE MEASURES
    roc_auc     chance that a random fire row scores above a random no-fire
                row. 0.5 is random.
    capture_10  each day, take the 10 percent of cells with the highest
                score. The share of fire events that start in them. Random = 10%.

LIMITS OF THIS EXPERIMENT
    - The LightGBM settings are fixed (LGB_SETTINGS), not tuned per label.
      Only the number of trees is chosen on the validation year.
    - The split differs from the pipeline's (test years 2019-2020 here),
      because the wildfire record ends in 2020. A1 uses the same split, so
      A1 against A2 is a fair comparison.
    - One region only.
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
SEED = 15774
MAP_RADIUS_M = 10_000
RESPONSE_MINUTES = 20
FLEET_SIZES = (5, 10, 20, 40)
N_BOOTSTRAP = 1000

WEATHER = ["vs_prev", "wind_dir_sin_prev", "wind_dir_cos_prev", "tmmx_prev", "rmin_prev", "vpd_prev",
           "pr_prev", "fm100_prev", "fm1000_prev", "erc_prev", "bi_prev"]
CALENDAR = ["day_of_year", "day_of_week"]
TRAITS = ["sra_frac", "fuel_grass", "fuel_grass_shrub", "fuel_shrub", "fuel_timber_understory",
          "fuel_timber_litter", "fuel_urban", "fuel_agriculture", "fuel_water_snow_barren",
          "housing_units", "housing_units_10km", "population", "road_dist_km", "major_road_dist_km", "road_km"]
FEATURES = WEATHER + CALENDAR + TRAITS          # the same 28 features as step 09
LGB_SETTINGS = {"objective": "binary", "learning_rate": 0.03, "feature_fraction": 0.8, "lambda_l2": 10.0,
                "num_leaves": 8, "min_child_samples": 500, "seed": SEED, "deterministic": True,
                "force_row_wise": True, "verbose": -1}

# ---------------------------------------------------------------------------
# 1. Read the features and attach the recorded-wildfire labels
# ---------------------------------------------------------------------------
data = pd.read_parquet(PROCESSED / "features_pilot.parquet")
traits = pd.read_parquet(PROCESSED / "cell_traits_pilot.parquet").set_index("cell_id")
fires = pd.read_parquet(ROOT / "data" / "interim" / "fpa_fod_ca_matched.parquet")
fires["date"] = pd.to_datetime(fires.discovery).dt.normalize()
fires = fires[fires.cell_id.isin(traits.index) & fires.date.dt.month.isin([6, 7, 8, 9])]
print(f"Recorded wildfires in the pilot study cells, June-September 2012-2020: {len(fires):,}")
print("    by cause:", fires.NWCG_CAUSE_CLASSIFICATION.value_counts().to_dict())
print("    by size class (A = under 0.25 acres ... G = 5,000 acres or more):",
      fires.FIRE_SIZE_CLASS.value_counts().sort_index().to_dict())


def attach(name, subset):
    """Add a column: the number of recorded wildfires of `subset` in each cell on each day."""
    global data
    n_rows = len(data)
    count = subset.groupby(["cell_id", "date"]).size().rename(name).reset_index()
    data = data.merge(count, on=["cell_id", "date"], how="left", validate="one_to_one")
    data[name] = data[name].fillna(0)
    assert len(data) == n_rows


attach("n_recorded", fires)
attach("n_recorded_human", fires[fires.NWCG_CAUSE_CLASSIFICATION == "Human"])
attach("n_recorded_natural", fires[fires.NWCG_CAUSE_CLASSIFICATION == "Natural"])
attach("n_recorded_10ac", fires[fires.FIRE_SIZE >= 10])
labels = {"satellite": data.label.values,
          "recorded": (data.n_recorded > 0).values.astype("int8"),
          "recorded_human": (data.n_recorded_human > 0).values.astype("int8"),
          "recorded_natural": (data.n_recorded_natural > 0).values.astype("int8"),
          "recorded_10ac": (data.n_recorded_10ac > 0).values.astype("int8")}

rng = np.random.default_rng(SEED)
tie_break = rng.random(len(data))                       # fixed random numbers to break ties in rankings
day_number = data.date.values.astype("datetime64[D]").astype(int)
years = data.year.values


# ---------------------------------------------------------------------------
# 2. Helpers (the same definitions as step 09)
# ---------------------------------------------------------------------------
def capture_daily(y, score, day, tie, percent=10):
    """Share of fire events that start in the top `percent` of cells of their day."""
    order = np.lexsort((tie, -score, day))
    d = day[order]
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    sizes = np.diff(np.r_[starts, len(d)])
    position = np.arange(len(d)) - np.repeat(starts, sizes)
    return y[order][position < np.repeat(np.ceil(sizes * percent / 100), sizes)].sum() / y.sum()


def historical_map(train, y):
    """Each cell's fire rate in the training years, smoothed over cells within MAP_RADIUS_M."""
    cell = pd.DataFrame({"cell_id": data.cell_id.values[train], "y": y[train]}).groupby("cell_id").y.agg(["sum", "size"])
    cell = cell.join(traits[["x_m", "y_m"]])
    near = cKDTree(cell[["x_m", "y_m"]].values).query_ball_point(cell[["x_m", "y_m"]].values, r=MAP_RADIUS_M)
    base = y[train].mean()
    cell["rate"] = [(cell["sum"].values[i].sum() + 1) / (cell["size"].values[i].sum() + 1 / base) for i in near]
    return data.cell_id.map(cell.rate).values


def fit(train, valid, y, columns):
    """Train LightGBM. The number of trees is chosen on the validation year."""
    return lgb.train(LGB_SETTINGS, lgb.Dataset(data.loc[train, columns], y[train]), num_boost_round=1500,
                     valid_sets=[lgb.Dataset(data.loc[valid, columns], y[valid])],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def one_run(name, train_label, test_label, train_years, valid_year, test_years):
    """Train on one label, score on another (usually the same), and return one row of results."""
    train, valid, test = (years >= train_years[0]) & (years <= train_years[1]), years == valid_year, \
        (years >= test_years[0]) & (years <= test_years[1])
    y_fit, y_test = labels[train_label], labels[test_label][test]
    model = fit(train, valid, y_fit, FEATURES)
    weather_model = fit(train, valid, y_fit, WEATHER + CALENDAR)      # no cell traits: can it tell days apart?
    erc = LogisticRegression(C=1e6, max_iter=1000).fit(data.loc[train, ["erc_prev"]], y_fit[train])
    scores = {"lightgbm": model.predict(data.loc[test, FEATURES], num_iteration=model.best_iteration),
              "historical_map": historical_map(train, y_fit)[test],
              "erc_only": erc.predict_proba(data.loc[test, ["erc_prev"]])[:, 1],
              "lightgbm_weather_only": weather_model.predict(data.loc[test, WEATHER + CALENDAR],
                                                             num_iteration=weather_model.best_iteration)}
    gain = pd.Series(model.feature_importance("gain", iteration=model.best_iteration), FEATURES)
    row = {"run": name, "trained_on": train_label, "scored_on": test_label,
           "train_years": f"{train_years[0]}-{train_years[1]}", "test_years": f"{test_years[0]}-{test_years[1]}",
           "train_fire_rows": int(y_fit[train].sum()), "test_fire_rows": int(y_test.sum()),
           "weather_share_of_gain": gain[WEATHER].sum() / gain.sum()}
    for m, s in scores.items():
        row[f"roc_auc_{m}"] = roc_auc_score(y_test, s)
        row[f"capture_10_{m}"] = capture_daily(y_test, s, day_number[test], tie_break[test])
    return row, model, test, scores["lightgbm"]


# ---------------------------------------------------------------------------
# 3. Part 1: the forecast under each label
# ---------------------------------------------------------------------------
SPLIT = ((2012, 2017), 2018, (2019, 2020))
rows = []
for name, label in (("A1", "satellite"), ("A2", "recorded"), ("A3", "recorded_human"),
                    ("A4", "recorded_natural"), ("A5", "recorded_10ac")):
    rows.append(one_run(name, label, label, *SPLIT)[0])
rows.append(one_run("B (4 training years)", "recorded", "recorded", (2014, 2017), 2018, (2019, 2020))[0])
rows.append(one_run("B (2 training years)", "recorded", "recorded", (2016, 2017), 2018, (2019, 2020))[0])
row_c, _, test_c, score_c = one_run("C", "recorded", "satellite", (2012, 2019), 2020, (2024, 2025))
rows.append(row_c)
forecast = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
forecast.to_csv(TABLES / "experiment_label_forecast_pilot.csv", index=False)
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 40)
print("\nPART 1. The same features and model, different labels (wrote outputs/tables/experiment_label_forecast_pilot.csv):")
print(forecast.drop(columns=["trained_on", "scored_on"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# How uncertain is run C? Resample its test days.
y_c, day_c, tie_c = labels["satellite"][test_c], day_number[test_c], tie_break[test_c]
unique_days = np.unique(day_c)
rows_of_day = {d: np.flatnonzero(day_c == d) for d in unique_days}
auc_c = []
for _ in range(300):
    idx = np.concatenate([rows_of_day[d] for d in rng.choice(unique_days, len(unique_days))])
    if y_c[idx].sum():
        auc_c.append(roc_auc_score(y_c[idx], score_c[idx]))
print(f"Run C, ROC AUC 90 percent interval: {np.quantile(auc_c, 0.05):.3f} to {np.quantile(auc_c, 0.95):.3f}")

# ---------------------------------------------------------------------------
# 4. Part 2: staging with the recorded-wildfire forecast, test years 2019-2020
# ---------------------------------------------------------------------------
train, valid, test = (years >= 2012) & (years <= 2017), years == 2018, (years >= 2019) & (years <= 2020)
y_rec = labels["recorded"]
model = fit(train, valid, y_rec, FEATURES)
data["p_lightgbm"] = model.predict(data[FEATURES], num_iteration=model.best_iteration)
data["p_map"] = historical_map(train, y_rec)

rows_test = data[test]
cell_ids = np.sort(traits.index.values)
days = np.sort(rows_test.date.unique())
n_cells, n_days = len(cell_ids), len(days)


def day_by_cell(column):
    return rows_test.pivot(index="date", columns="cell_id", values=column).loc[days, cell_ids].values.astype(float)


events, events_10ac = day_by_cell("n_recorded"), day_by_cell("n_recorded_10ac")
events_natural, events_human = day_by_cell("n_recorded_natural"), day_by_cell("n_recorded_human")
homes_weight = 1 + traits.loc[cell_ids, "housing_units_10km"].values
risk = {"uniform": np.ones((1, n_cells)), "historical_map": day_by_cell("p_map")[:1],
        "lightgbm": day_by_cell("p_lightgbm"), "perfect": events}

# Coverage at RESPONSE_MINUTES, exactly as in step 11.
times = pd.read_parquet(PROCESSED / "drive_times_pilot.parquet")
site_ids = pd.read_parquet(PROCESSED / "sites_pilot.parquet").source_id.values
cell_pos, site_pos = pd.Series(np.arange(n_cells), cell_ids), pd.Series(np.arange(len(site_ids)), site_ids)
within = times[times.road_minutes <= RESPONSE_MINUTES]
station_rows, site_rows = within[within.source_type == "station"], within[within.source_type == "site"]
fixed = np.zeros(n_cells, bool)
fixed[cell_pos[station_rows.cell_id.unique()].values] = True
reach = csr_matrix((np.ones(len(site_rows)), (cell_pos[site_rows.cell_id].values, site_pos[site_rows.source_id].values)),
                   shape=(n_cells, len(site_ids)))
open_cells = np.flatnonzero(~fixed & (reach.sum(axis=1).A1 > 0))
a = reach[open_cells]
useful_sites = np.flatnonzero(a.sum(axis=0).A1 > 0)
a = a[:, useful_sites]


def solve(cell_risk, k):
    """The maximal covering model of step 11: stage k engines to cover the most risk."""
    r = cell_risk[open_cells]
    if r.sum() <= 0:
        return np.array([], dtype=int)
    n_y, n_x = a.shape
    result = milp(np.r_[np.zeros(n_x), -r / r.sum()], integrality=np.r_[np.ones(n_x), np.zeros(n_y)], bounds=Bounds(0, 1),
                  constraints=LinearConstraint(vstack([hstack([-a, eye(n_y)]), csr_matrix(np.r_[np.ones(n_x), np.zeros(n_y)])]),
                                               -np.inf, np.r_[np.zeros(n_y), k]))
    assert result.success
    return useful_sites[result.x[:n_x] > 0.5]


def covered(staged):
    out = fixed.copy()
    if len(staged):
        out |= reach[:, staged].sum(axis=1).A1 > 0
    return out


# Where do recorded wildfires start, relative to the stations?
reach_rows = []
for name, e in (("all recorded wildfires", events), ("human cause", events_human), ("natural cause (lightning)", events_natural),
                ("10 acres or more", events_10ac)):
    reach_rows.append({"fires": name, "count": int(e.sum()), "within_station_reach": int(e[:, fixed].sum()),
                       "share_within_station_reach": e[:, fixed].sum() / e.sum(),
                       "outside_station_reach": int(e[:, ~fixed].sum()),
                       "of_those_a_site_can_reach": int(e[:, open_cells].sum())})
reach_table = pd.DataFrame(reach_rows)
reach_table.to_csv(TABLES / "experiment_label_reach_pilot.csv", index=False)
print(f"\nPART 2. Recorded wildfires in 2019-2020 and the {RESPONSE_MINUTES}-minute reach of stations "
      "(wrote outputs/tables/experiment_label_reach_pilot.csv):")
print(reach_table.to_string(index=False, formatters={"share_within_station_reach": "{:.1%}".format}))

draws = rng.integers(0, n_days, size=(N_BOOTSTRAP, n_days))
station_hits = events[:, fixed].sum()
staging = []
for weight_name, plan_weight in (("homes", homes_weight), ("none", np.ones(n_cells))):
    for k in FLEET_SIZES:
        hits = {}
        for policy, r in risk.items():
            same_plan, hit = None, np.zeros(n_days)
            for d in range(n_days):
                if len(r) == 1:                               # the same plan every day
                    same_plan = solve(r[0] * plan_weight, k) if same_plan is None else same_plan
                    staged = same_plan
                else:
                    staged = solve(r[d] * plan_weight, k)
                hit[d] = events[d][covered(staged)].sum()
            hits[policy] = hit
        diff = hits["lightgbm"][draws].sum(axis=1) - hits["historical_map"][draws].sum(axis=1)
        for policy, hit in hits.items():
            staging.append({"plan_weight": weight_name, "K": k, "policy": policy,
                            "recorded_wildfires": int(events.sum()), "within_reach": int(hit.sum()),
                            "share_within_reach": hit.sum() / events.sum(),
                            "added_beyond_stations": int(hit.sum() - station_hits),
                            "lightgbm_minus_map": int(hits["lightgbm"].sum() - hits["historical_map"].sum()) if policy == "lightgbm" else np.nan,
                            "difference_low": np.quantile(diff, 0.05) if policy == "lightgbm" else np.nan,
                            "difference_high": np.quantile(diff, 0.95) if policy == "lightgbm" else np.nan,
                            "share_of_resamples_lightgbm_better": (diff > 0).mean() if policy == "lightgbm" else np.nan})
        print(f"    replayed plan weight '{weight_name}', K = {k}", flush=True)
staging = pd.DataFrame(staging)
staging.to_csv(TABLES / "experiment_label_staging_pilot.csv", index=False)
print("\nStaging replay 2019-2020, recorded wildfires within reach (wrote outputs/tables/experiment_label_staging_pilot.csv):")
print(staging.to_string(index=False, na_rep="", formatters={"share_within_reach": "{:.1%}".format,
                                                            "share_of_resamples_lightgbm_better": "{:.1%}".format}))
