"""Experiment 05: can LightGBM train on a sample of the no-fire rows without losing skill?

THIS IS AN EXPERIMENT, NOT A PIPELINE STEP
    It supports one decision for stage 3 (statewide). Step 09 as written needs
    about 8 to 10 GB of memory statewide, more than the 8 GB laptop has.
    Training on every fire row plus a sample of the no-fire rows cuts that to
    a fraction. This experiment checks, on the pilot, whether the sample costs
    forecast or staging skill. It changes no pipeline file.

THE QUESTION
    Fires are rare: about 4 in 1,000 training cell-days have one. Most no-fire rows tell the
    model little that it has not already seen. If the model trains on all fire
    rows and only 10% (or 2%) of no-fire rows, is it as good as the model
    trained on every row?

WHAT IT DOES (settings fixed before the run)
    1. Reads the pilot feature table and uses step 09's stage 2 features, split
       (train 2012-2017, validation 2018, test 2019-2020) and LightGBM settings.
    2. Trains LightGBM on the training years with every row (100%), and with
       all fire rows plus 10% and 2% of no-fire rows. Each sampled no-fire row
       gets the weight 1 / sample share, so the forecast keeps its real scale.
       Each sample is drawn with 3 different seeds, so one lucky draw cannot
       decide the result. The validation year is never sampled.
    3. Checks that the 100% model reproduces step 09's stored forecast.
    4. Scores the test years as step 09 does: ROC AUC, average precision, the
       share of fires in the top 10% of cells each day, and predicted against
       observed fires.
    5. Replays the staging as step 11 does (main run: 20 minutes, road times,
       plan weight 1 + log(1 + homes), whole pilot region) at K = 5, 8, 12, 20
       and 40, and counts fires within reach.
    6. Compares each sampled model with the 100% model, paired by test day.

PRE-SET CHECK (written before the run; the team decides what to do with it)
    The 10% sample "matches" the full model if, for every seed:
      - ROC AUC is within 0.005 of the full model,
      - the daily top-10% share's 90% interval of the difference includes 0,
      - fires reached at K = 8 differ by at most 2 of 741.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/experiments/exp05_negative_sampling.py

    About 10 to 20 minutes.

INPUTS
    data/processed/features_pilot.parquet               (step 08) the feature table
    data/processed/predictions_pilot_recorded_stage2.parquet (step 09) stored forecasts, for the check
    data/processed/cell_traits_pilot.parquet            (step 08) cells and homes
    data/processed/drive_times_pilot.parquet            (step 10) drive times
    data/processed/sites_pilot.parquet                  (step 10) candidate staging sites

OUTPUTS
    outputs/tables/experiment_sampling_forecast_pilot.csv   one row per model: test scores, training rows
    outputs/tables/experiment_sampling_staging_pilot.csv    one row per model and K: fires within reach
    outputs/tables/experiment_sampling_vs_full_pilot.csv    paired differences from the 100% model

LIMITS
    - The tree settings tried (leaves, minimum rows per leaf) are step 09's.
      With fewer rows, a different grid might suit the sample better.
    - Pilot only. Statewide has more fires per tile of the map, which should
      make sampling safer, not riskier.
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

# ---------------------------------------------------------------------------
# Settings (step 09 and step 11 values, copied)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
REGION = "pilot"
RUN = "pilot_recorded_stage2"
LABEL, EVENTS = "rec_label", "rec_n_events"
TRAIN_YEARS, VALID_YEARS, TEST_YEARS = (2012, 2017), (2018, 2018), (2019, 2020)
SEED = 15774
WEATHER = ["vs_prev", "wind_dir_sin_prev", "wind_dir_cos_prev", "tmmx_prev", "rmin_prev", "vpd_prev",
           "pr_prev", "fm100_prev", "fm1000_prev", "erc_prev", "bi_prev"]
CALENDAR = ["day_of_year", "day_of_week"]
TRAITS = ["sra_frac", "fuel_grass", "fuel_grass_shrub", "fuel_shrub", "fuel_timber_understory",
          "fuel_timber_litter", "fuel_urban", "fuel_agriculture", "fuel_water_snow_barren",
          "housing_units", "housing_units_10km", "population", "road_dist_km", "major_road_dist_km", "road_km"]
RECREATION = ["camp_sites_10km", "picnic_fire_10km", "trailheads_10km", "boat_launches_10km", "camp_site_dist_km"]
RECENT_WEATHER = [f"{v}_mean{k}d" for v in ("erc", "vpd", "tmmx", "vs") for k in (3, 7)] + ["days_since_rain"]
PAST_FIRES = ["past_fires_cell", "past_fires_10km"]
FEATURES = WEATHER + RECENT_WEATHER + CALENDAR + TRAITS + RECREATION + PAST_FIRES     # step 09 "stage2"
LIGHTGBM_GRID = [{"num_leaves": leaves, "min_child_samples": rows} for leaves in (4, 8, 16) for rows in (500, 2000)]
LIGHTGBM_FIXED = {"objective": "binary", "learning_rate": 0.03, "feature_fraction": 0.8, "lambda_l2": 10.0,
                  "seed": SEED, "deterministic": True, "force_row_wise": True, "verbose": -1}
MAX_TREES, STOP_AFTER = 2000, 50

SAMPLE_SHARES = (0.10, 0.02)      # share of no-fire training rows kept
SAMPLE_SEEDS = (1, 2, 3)          # three draws per share
FLEET_SIZES = (5, 8, 12, 20, 40)
MAIN_K, MINUTES = 8, 20
N_BOOTSTRAP = 1000
CHECK_AUC, CHECK_FIRES = 0.005, 2  # the pre-set check (see the header)

# ---------------------------------------------------------------------------
# 1. Data and split (as step 09)
# ---------------------------------------------------------------------------
data = pd.read_parquet(PROCESSED / f"features_{REGION}.parquet")
data = data[data.year.between(TRAIN_YEARS[0], TEST_YEARS[1])].reset_index(drop=True)
assert data[LABEL].notna().all() and data[FEATURES].notna().all().all()
is_train = data.year.between(*TRAIN_YEARS).values
is_valid = data.year.between(*VALID_YEARS).values
is_test = data.year.between(*TEST_YEARS).values
y = data[LABEL].astype(int).values
X = data[FEATURES]
print(f"Rows 2012-2020: {len(data):,}. Training rows: {is_train.sum():,}, of which with a fire: {y[is_train].sum():,} "
      f"({y[is_train].mean():.4%})", flush=True)

stored = pd.read_parquet(PROCESSED / f"predictions_{RUN}.parquet")
assert len(stored) == len(data) and (stored.cell_id.values == data.cell_id.values).all() \
    and (stored.date.values == data.date.values).all(), "stored forecasts are not in the feature table's row order"


# ---------------------------------------------------------------------------
# 2. Train LightGBM on all rows or on a sample of no-fire rows
# ---------------------------------------------------------------------------
def train(share, seed):
    """Step 09's LightGBM search, on all fire rows plus `share` of no-fire training rows.

    Returns the forecast for every row and the number of training rows used.
    """
    rows = np.flatnonzero(is_train)
    w = np.ones(len(rows))
    if share < 1:
        keep = (y[rows] == 1) | (np.random.default_rng(seed).random(len(rows)) < share)
        rows = rows[keep]
        w = np.where(y[rows] == 1, 1.0, 1 / share)      # a kept no-fire row stands for 1 / share rows
    train_set = lgb.Dataset(X.iloc[rows], y[rows], weight=w if share < 1 else None)
    valid_set = lgb.Dataset(X[is_valid], y[is_valid], reference=train_set)
    best = None
    for grid in LIGHTGBM_GRID:
        booster = lgb.train({**LIGHTGBM_FIXED, **grid}, train_set, num_boost_round=MAX_TREES, valid_sets=[valid_set],
                            callbacks=[lgb.early_stopping(STOP_AFTER, verbose=False)])
        loss = log_loss(y[is_valid], booster.predict(X[is_valid], num_iteration=booster.best_iteration))
        if best is None or loss < best[0]:
            best = (loss, booster, f"leaves={grid['num_leaves']}, min_rows={grid['min_child_samples']}, "
                                   f"trees={booster.best_iteration}")
    _, booster, setting = best
    return booster.predict(X, num_iteration=booster.best_iteration), len(rows), setting


forecasts, train_rows, settings = {}, {}, {}
for share, seed in [(1.0, 0)] + [(s, k) for s in SAMPLE_SHARES for k in SAMPLE_SEEDS]:
    name = "full" if share == 1 else f"{share:.0%} seed {seed}"
    t = time.time()
    forecasts[name], train_rows[name], settings[name] = train(share, seed)
    print(f"  trained {name:<14s} on {train_rows[name]:>9,} rows, chose {settings[name]} ({time.time() - t:.0f} s)", flush=True)

# Step 09 stores its forecast as 32-bit numbers, so round ours the same way before comparing.
gap = np.abs(forecasts["full"].astype("float32") - stored.p_lightgbm.values).max()
print(f"Check: the 100% model against step 09's stored forecast, largest difference {gap:.2e}")
assert gap == 0, "the 100% model does not reproduce step 09"

# ---------------------------------------------------------------------------
# 3. Forecast scores on the test years (as step 09)
# ---------------------------------------------------------------------------
tie_break = np.random.default_rng(SEED).random(len(data))   # step 09's tie breaker
day_number = data.date.values.astype("datetime64[D]").astype(int)


def capture_daily(labels, score, day, tie, percent=10):
    """Share of fire events that start in the top `percent` of cells of their day."""
    order = np.lexsort((tie, -score, day))
    day_sorted = day[order]
    starts = np.flatnonzero(np.r_[True, day_sorted[1:] != day_sorted[:-1]])
    sizes = np.diff(np.r_[starts, len(day_sorted)])
    position = np.arange(len(day_sorted)) - np.repeat(starts, sizes)
    picked = position < np.repeat(np.ceil(sizes * percent / 100), sizes)
    return labels[order][picked].sum() / labels.sum()


t_y, t_day, t_tie = y[is_test], day_number[is_test], tie_break[is_test]
forecast_rows = []
for name, p in forecasts.items():
    s = p[is_test]
    forecast_rows.append({"model": name, "training_rows": train_rows[name], "setting": settings[name],
                          "roc_auc": roc_auc_score(t_y, s), "average_precision": average_precision_score(t_y, s),
                          "capture_daily_10": capture_daily(t_y, s, t_day, t_tie),
                          "predicted_per_observed": s.sum() / t_y.sum()})
forecast_table = pd.DataFrame(forecast_rows)

# ---------------------------------------------------------------------------
# 4. Staging replay (as step 11, main setting)
# ---------------------------------------------------------------------------
test = data.loc[is_test, ["date", "cell_id", EVENTS]].copy()
for name, p in forecasts.items():
    test[name] = p[is_test]
traits = pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet").set_index("cell_id")
cell_ids = np.sort(traits.index.values)
days = np.sort(test.date.unique())
n_cells, n_days = len(cell_ids), len(days)
weight = 1 + np.log1p(traits.loc[cell_ids, "housing_units_10km"].values)     # step 11 PLAN_WEIGHT "log_homes"


def day_by_cell(column):
    """One row per test day, one column per cell."""
    return test.pivot(index="date", columns="cell_id", values=column).loc[days, cell_ids].values.astype(float)


events = day_by_cell(EVENTS)
times = pd.read_parquet(PROCESSED / f"drive_times_{REGION}.parquet")
times = times[times.cell_id.isin(cell_ids) & (times.road_minutes <= MINUTES)]
site_ids = pd.read_parquet(PROCESSED / f"sites_{REGION}.parquet").source_id.values
cell_pos = pd.Series(np.arange(n_cells), index=cell_ids)
site_pos = pd.Series(np.arange(len(site_ids)), index=site_ids)
fixed = np.zeros(n_cells, bool)
fixed[cell_pos[times[times.source_type == "station"].cell_id.unique()].values] = True
si = times[times.source_type == "site"]
reach = csr_matrix((np.ones(len(si)), (cell_pos[si.cell_id].values, site_pos[si.source_id].values)),
                   shape=(n_cells, len(site_ids)))
open_cells = np.flatnonzero(~fixed & (reach.sum(axis=1).A1 > 0))
a = reach[open_cells]
useful = np.flatnonzero(a.sum(axis=0).A1 > 0)
a = a[:, useful]


def solve(risk, k):
    """Step 11's maximal covering model: staged sites that cover the most risk with k engines."""
    r = risk[open_cells]
    if r.sum() <= 0:
        return np.array([], dtype=int)
    n_y, n_x = a.shape
    cost = np.r_[np.zeros(n_x), -r / r.sum()]
    result = milp(cost, integrality=np.r_[np.ones(n_x), np.zeros(n_y)], bounds=Bounds(0, 1),
                  constraints=LinearConstraint(vstack([hstack([-a, eye(n_y)]), csr_matrix(np.r_[np.ones(n_x), np.zeros(n_y)])]),
                                               -np.inf, np.r_[np.zeros(n_y), k]))
    assert result.success, f"the solver failed: {result.message}"
    return useful[result.x[:n_x] > 0.5]


hits = {}
for name in forecasts:
    risk = day_by_cell(name)
    for k in FLEET_SIZES:
        hit = np.zeros(n_days)
        for d in range(n_days):
            staged = solve(risk[d] * weight, k)
            cov = fixed | (reach[:, staged].sum(axis=1).A1 > 0) if len(staged) else fixed
            hit[d] = events[d][cov].sum()
        hits[(name, k)] = hit
    print(f"  replayed {name}", flush=True)
staging_table = pd.DataFrame([{"model": n, "K": k, "fire_events": int(events.sum()), "within_reach": int(h.sum())}
                              for (n, k), h in hits.items()])
full_k8 = int(hits[("full", MAIN_K)].sum())
print(f"Check: the 100% model reaches {full_k8} of {int(events.sum())} fires at K = {MAIN_K} (step 11 main run: 677)")

# ---------------------------------------------------------------------------
# 5. Paired differences from the 100% model (resampled test days)
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
draws = rng.integers(0, n_days, size=(N_BOOTSTRAP, n_days))
test_days = np.unique(t_day)
rows_of_day = [np.flatnonzero(t_day == d) for d in test_days]
cap_draws = []
for b in range(500):            # step 09 uses 500 resamples for the forecast measures
    drawn = rng.choice(len(test_days), size=len(test_days), replace=True)
    idx = np.concatenate([rows_of_day[d] for d in drawn])
    new_day = np.repeat(np.arange(len(drawn)), [len(rows_of_day[d]) for d in drawn])
    cap_draws.append((idx, new_day))

versus = []
full_test = forecasts["full"][is_test]
for name in forecasts:
    if name == "full":
        continue
    s = forecasts[name][is_test]
    cap_diff = np.array([capture_daily(t_y[i], s[i], nd, t_tie[i]) - capture_daily(t_y[i], full_test[i], nd, t_tie[i])
                         for i, nd in cap_draws])
    f_row = forecast_table.set_index("model")
    row = {"model": name,
           "roc_auc_difference": f_row.loc[name, "roc_auc"] - f_row.loc["full", "roc_auc"],
           "capture_daily_10_difference": f_row.loc[name, "capture_daily_10"] - f_row.loc["full", "capture_daily_10"],
           "capture_low": np.quantile(cap_diff, 0.05), "capture_high": np.quantile(cap_diff, 0.95)}
    for k in FLEET_SIZES:
        diff = hits[(name, k)][draws].sum(axis=1) - hits[("full", k)][draws].sum(axis=1)
        row[f"fires_K{k}"] = int(hits[(name, k)].sum() - hits[("full", k)].sum())
        row[f"fires_K{k}_low"], row[f"fires_K{k}_high"] = np.quantile(diff, 0.05), np.quantile(diff, 0.95)
    row["passes_preset_check"] = (abs(row["roc_auc_difference"]) <= CHECK_AUC and row["capture_low"] <= 0 <= row["capture_high"]
                                  and abs(row[f"fires_K{MAIN_K}"]) <= CHECK_FIRES)
    versus.append(row)
versus = pd.DataFrame(versus)

TABLES.mkdir(parents=True, exist_ok=True)
forecast_table.to_csv(TABLES / f"experiment_sampling_forecast_{REGION}.csv", index=False)
staging_table.to_csv(TABLES / f"experiment_sampling_staging_{REGION}.csv", index=False)
versus.to_csv(TABLES / f"experiment_sampling_vs_full_{REGION}.csv", index=False)

print(f"\nFORECAST on the test years, 741 fires (wrote outputs/tables/experiment_sampling_forecast_{REGION}.csv):")
print(forecast_table.drop(columns="setting").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nFIRES WITHIN {MINUTES} MINUTES by K (wrote outputs/tables/experiment_sampling_staging_{REGION}.csv):")
print(staging_table.pivot(index="model", columns="K", values="within_reach").loc[list(forecasts)].to_string())
print(f"\nDIFFERENCE FROM THE 100% MODEL, 90% intervals (wrote outputs/tables/experiment_sampling_vs_full_{REGION}.csv):")
for r in versus.itertuples():
    print(f"  {r.model:<14s} ROC AUC {r.roc_auc_difference:+.4f}; top-10% share {r.capture_daily_10_difference:+.1%} "
          f"({r.capture_low:+.1%} to {r.capture_high:+.1%}); fires at K = 8 {r.fires_K8:+d} "
          f"({r.fires_K8_low:+.0f} to {r.fires_K8_high:+.0f}); K = 20 {r.fires_K20:+d}; pre-set check: "
          f"{'passes' if r.passes_preset_check else 'fails'}")
