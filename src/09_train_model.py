"""Step 09: train the ignition forecast and measure how good it is.

WHAT THIS SCRIPT DOES
    It trains five forecasts of "a fire event starts in this cell today" and
    compares them on years the models never saw. The five, from simple to complex:

      base_rate        the same probability for every cell and every day
      erc_only         logistic regression on one input: yesterday's energy
                       release component (ERC), a standard fire-danger index
      historical_map   each cell's fire rate in the training years, smoothed
                       over neighboring cells. No weather. It answers "where
                       do fires usually start?"
      logistic         logistic regression on all features
      lightgbm         gradient-boosted decision trees on all features

    THIS is the step with predictive models. Logistic regression fits one
    weight per feature. LightGBM builds many small decision trees, each one
    correcting the errors of the trees before it.

WHY FIVE MODELS
    A forecast is only useful if it beats simple alternatives. erc_only is what
    a duty chief already has. historical_map is what a fixed seasonal plan
    would use. The full models must beat both to justify daily restaging.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/09_train_model.py                     # recorded-wildfire label (the main run)
    .venv/bin/python -I src/09_train_model.py satellite           # satellite label (kept for comparison)
    .venv/bin/python -I src/09_train_model.py recorded holidays   # recorded label plus holiday features
    .venv/bin/python -I src/09_train_model.py recorded recreation
    .venv/bin/python -I src/09_train_model.py recorded recreation_holidays
    .venv/bin/python -I src/09_train_model.py recorded stage2      # stage 2
    .venv/bin/python -I src/09_train_model.py recorded stage2 statewide             # stage 3
    .venv/bin/python -I src/09_train_model.py recorded stage2_lightning statewide   # stage 3 with lightning
    .venv/bin/python -I src/09_train_model.py recorded stage2 statewide full        # stage 3, every row (cloud)

THE REGION (third argument, default "pilot")
    pilot       the four pilot units, every training row (method choice 1)
    statewide   all of California (stage 3). Recorded label only: the
                statewide feature table stops in 2020. Trains on all fire rows
                plus 10% of no-fire rows (method choice 8). The statewide run
                takes about 1 to 2 hours, most of it for the confidence intervals.

THE SAMPLE (fourth argument, statewide only, default "sample")
    sample      all fire rows plus 10% of no-fire training rows (method choice 8)
    full        every training row, like the pilot. Needs more memory than
                the 8 GB laptop has, so it runs in the cloud (approved by the
                team lead, 2026-11-26). The run name gets "_full", so it never
                overwrites the 10% results. Step 12 compares the two.

THE FEATURE SET (second argument, default "base")
    base        the 28 features of the pilot: prior-day weather, calendar, cell traits
    holidays    base plus july4_day, july4_window and labor_day_weekend
                (added 2026-11-18; see step 08, method choice 8)
    recreation  base plus counts of campgrounds, picnic and fire sites,
                trailheads and boat launches near each cell, and the
                distance to the nearest campground (step 08, method choice 9)
    recreation_holidays   recreation plus the holiday flags and the
                "holiday x place" columns (step 08, method choice 9)
    stage2      recreation plus the stage 2 columns (added 2026-11-23):
                3-day and 7-day weather means, days since rain, and the
                past fire rate from the 10 seasons before the row's year
                (step 08, method choices 10 and 11). No holiday columns:
                the team left them out after they added nothing.
    stage2_lightning   stage2 plus four lightning columns from step 08b
                (added 2026-11-25, design approved before any result): flashes
                near the cell on the day before and over the 3 and 7 days
                before. Recorded label only (lightning data ends in 2020).

THE LABEL
    recorded    a recorded wildfire (USFS FPA FOD) was discovered in the cell
                that day. The main label since 2026-11-18 (option 1A in
                docs/Decision - Forecast Signal Options.md).
    satellite   a satellite fire event started in the cell that day. The
                main label before 2026-11-18. Kept so its results can be
                compared and reproduced.

INPUTS
    data/processed/features_<region>.parquet     (step 08)
    data/processed/cell_traits_<region>.parquet  (step 08) cell positions, for historical_map
    data/processed/lightning_<region>.parquet    (step 08b) only for stage2_lightning

OUTPUTS (<run> = <region>_<label>, plus _<feature set> if it is not "base".
         For example pilot_recorded, pilot_recorded_holidays or
         statewide_recorded_stage2_lightning)
    data/processed/predictions_<run>.parquet     every row's label and the five scores
    data/processed/models/lightgbm_<run>.txt     the trained LightGBM model
    outputs/tables/model_metrics_<run>.csv            the comparison, with confidence intervals
    outputs/tables/model_lift_<run>.csv               full models against the two simple ones
    outputs/tables/model_tuning_<run>.csv             settings tried on the validation year
    outputs/tables/model_calibration_<run>.csv        predicted against observed fire rates
    outputs/tables/model_feature_importance_<run>.csv which inputs the models use
    outputs/figures/model_capture_<run>.png           share of fires caught against share of cells staffed
    outputs/figures/model_calibration_<run>.png

THE SPLIT (by time, never random). It depends on the label:
                recorded     satellite
    train       2012-2017    2012-2022   the models learn from these years
    validation  2018         2023        used only to choose settings
    test        2019-2020    2024-2025   scored once, at the end. Nothing is tuned on it.
    The wildfire record ends in 2020, so the recorded label cannot use later
    years. Rows without a label are left out.
    Days in the same season share weather. A random split would put near-copies
    of test days into training and make every model look better than it is.

THE MEASURES
    average_precision   area under the precision-recall curve. The right
                        summary for rare events. A random ranking scores
                        about the base rate (0.0002 here), so read it against
                        the base_rate row, not against 1.
    roc_auc             chance that a random fire row scores above a random
                        no-fire row. 0.5 is random.
    capture_daily_N     the measure closest to the staging decision. Each day,
                        take the N percent of cells with the highest score.
                        What share of all fire events started in those cells?
                        A random ranking captures N percent.
    capture_overall_N   the same, but the top N percent of all cell-days. It
                        also rewards knowing WHICH DAYS are dangerous.
    log_loss            how far the probabilities are from what happened.
                        Lower is better. Unlike the rankings above, it rewards
                        a model that raises the probability on risky days.
    brier               mean squared error of the probability. Lower is better.
    predicted_per_observed   total predicted fires / total observed fires.
                        1.0 means the probabilities are the right size overall.

    The metrics table also has a "test_holiday_days" split: the test rows on
    July 3 to 5 and on Labor Day weekend, for every feature set. Step 12
    compares two runs on it.

    Confidence intervals: the test set has few fire events, so every measure
    is uncertain. The script resamples the test DAYS with replacement
    N_BOOTSTRAP times and reports the middle 90 percent of the results.

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. Pilot: all rows are used. No negative sampling and no class weights,
       so the predicted probabilities keep their real size. (Statewide: see
       choice 8.)
    2. The test models are trained on the training years only. They are not
       refitted on the validation year after tuning. That keeps the split
       exactly as stated.
    3. Tuning picks the setting with the lowest validation log loss. With the
       satellite label the validation year has only 23 fire events, so the
       choice is noisy. The grid is kept small on purpose.
    4. historical_map uses the training years only, also when it is scored
       on later years. A cell's rate = fire events within
       MAP_RADIUS_KM of the cell / cell-days in that neighborhood.
    5. Ties in a ranking are broken at random with a fixed seed. erc_only has
       many ties, because ERC is a whole number shared by neighboring cells.
    6. Every random seed is fixed, so a rerun gives the same numbers.
    7. The satellite run keeps its original settings (MAX_TREES = 800), so it
       reproduces the results committed on 2026-11-15.
    8. Statewide (team lead's decision, 2026-11-24): the models learn from
       every training row with a fire plus 10% of the training rows without
       one, drawn at random with a fixed seed. Each kept no-fire row counts
       10 times (weight 1 / 0.10), so the probabilities keep their real size.
       All rows on the laptop would need 8 to 10 GB. Experiment 05 showed the
       pilot forecast keeps its skill at 10%. The draw depends only on the
       row order and the seed, so the runs with and without lightning learn
       from the same rows. The validation and test years are never sampled.
       historical_map and base_rate still use every training row.
    9. To save memory, features are copied only for the rows a model needs,
       and the scores are computed 500,000 rows at a time. The results are
       the same as computing them all at once (checked on the pilot).
   10. The lightning columns come from their own file (step 08b) and are
       joined by row position. The script checks that cell_id and date match
       on every row.

KNOWN LIMITS
    - The label limits in docs/Known Limitations - Labels.md apply to every
      number here.
    - Weather columns all end on the day before the forecast date.
    - Statewide models learn from a 10% sample of no-fire rows. The "full"
      run in the cloud is the final check on every row.
"""
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

REGION = sys.argv[3] if len(sys.argv) > 3 else "pilot"
if REGION not in ("pilot", "statewide"):
    raise SystemExit(f"Unknown region '{REGION}'. Use pilot or statewide")
SAMPLE = sys.argv[4] if len(sys.argv) > 4 else "sample"
if SAMPLE not in ("sample", "full") or (SAMPLE == "full" and REGION != "statewide"):
    raise SystemExit("The fourth argument is 'sample' or 'full', and 'full' is for statewide only")
# Share of no-fire TRAINING rows the models learn from (method choices 1 and 8).
# "full" uses every row; the pilot always does.
SAMPLE_SHARE = 1.0 if SAMPLE == "full" else {"pilot": 1.0, "statewide": 0.10}[REGION]
CHUNK_ROWS = 500_000              # rows scored at a time (method choice 9)
# Per label: the label column, the fire-count column, the split, the tree cap,
# and extra outcome columns that are copied into the predictions for step 11.
LABELS = {
    "recorded": {"label": "rec_label", "events": "rec_n_events",
                 "train": (2012, 2017), "valid": (2018, 2018), "test": (2019, 2020), "max_trees": 2000,
                 "extra": {"n_events_10ac": "rec_n_events_10ac", "satellite_n_events": "n_events"}},
    "satellite": {"label": "label", "events": "n_events",
                  "train": (2012, 2022), "valid": (2023, 2023), "test": (2024, 2025), "max_trees": 800,
                  "extra": {"label_2plus": "label_2plus"}},
}
LABEL = sys.argv[1] if len(sys.argv) > 1 else "recorded"
if LABEL not in LABELS:
    raise SystemExit(f"Unknown label '{LABEL}'. Use one of: {', '.join(LABELS)}")
SETTINGS = LABELS[LABEL]
if REGION == "statewide" and LABEL != "recorded":
    raise SystemExit("The statewide feature table stops in 2020. Use the recorded label.")
RUN = f"{REGION}_{LABEL}" + ("" if (len(sys.argv) <= 2 or sys.argv[2] == "base") else f"_{sys.argv[2]}") \
    + ("_full" if SAMPLE == "full" else "")
TRAIN_YEARS, VALID_YEARS, TEST_YEARS = SETTINGS["train"], SETTINGS["valid"], SETTINGS["test"]
SEED = 15774                      # fixed seed (the course number)
N_BOOTSTRAP = 500                 # resamples of test days for confidence intervals
CAPTURE_PERCENTS = (5, 10, 20)
MAP_RADIUS_KM = 10                # neighborhood for historical_map

WEATHER = ["vs_prev", "wind_dir_sin_prev", "wind_dir_cos_prev", "tmmx_prev", "rmin_prev", "vpd_prev",
           "pr_prev", "fm100_prev", "fm1000_prev", "erc_prev", "bi_prev"]
CALENDAR = ["day_of_year", "day_of_week"]
TRAITS = ["sra_frac", "fuel_grass", "fuel_grass_shrub", "fuel_shrub", "fuel_timber_understory",
          "fuel_timber_litter", "fuel_urban", "fuel_agriculture", "fuel_water_snow_barren",
          "housing_units", "housing_units_10km", "population", "road_dist_km", "major_road_dist_km", "road_km"]
HOLIDAYS = ["july4_day", "july4_window", "labor_day_weekend"]
RECREATION = ["camp_sites_10km", "picnic_fire_10km", "trailheads_10km", "boat_launches_10km", "camp_site_dist_km"]
HOLIDAY_X_PLACE = ["holiday_x_camp_sites", "holiday_x_trailheads", "july4_x_population"]
RECENT_WEATHER = [f"{v}_mean{k}d" for v in ("erc", "vpd", "tmmx", "vs") for k in (3, 7)] + ["days_since_rain"]
PAST_FIRES = ["past_fires_cell", "past_fires_10km"]
LIGHTNING = ["ltg_tile_prev", "ltg_3x3_prev", "ltg_3x3_3d", "ltg_3x3_7d"]      # step 08b
FEATURE_SETS = {"base": WEATHER + CALENDAR + TRAITS,
                "holidays": WEATHER + CALENDAR + HOLIDAYS + TRAITS,
                "recreation": WEATHER + CALENDAR + TRAITS + RECREATION,
                "recreation_holidays": WEATHER + CALENDAR + HOLIDAYS + TRAITS + RECREATION + HOLIDAY_X_PLACE,
                "stage2": WEATHER + RECENT_WEATHER + CALENDAR + TRAITS + RECREATION + PAST_FIRES,
                "stage2_lightning": WEATHER + RECENT_WEATHER + CALENDAR + TRAITS + RECREATION + PAST_FIRES + LIGHTNING}
FEATURE_SET = sys.argv[2] if len(sys.argv) > 2 else "base"
if FEATURE_SET not in FEATURE_SETS:
    raise SystemExit(f"Unknown feature set '{FEATURE_SET}'. Use one of: {', '.join(FEATURE_SETS)}")
FEATURES = FEATURE_SETS[FEATURE_SET]
# Counts with a long right tail. Logistic regression works better on their logarithm.
LOG_FEATURES = ["housing_units", "housing_units_10km", "population", "road_km", "pr_prev"]
LOG_FEATURES = [c for c in LOG_FEATURES + ["camp_sites_10km", "picnic_fire_10km", "trailheads_10km", "boat_launches_10km"]
                + PAST_FIRES + LIGHTNING if c in FEATURES]

LOGISTIC_C = [0.001, 0.01, 0.1, 1.0]          # strength of the penalty on large weights (smaller = stronger)
LIGHTGBM_GRID = [{"num_leaves": leaves, "min_child_samples": rows}
                 for leaves in (4, 8, 16) for rows in (500, 2000)]
LIGHTGBM_FIXED = {"objective": "binary", "learning_rate": 0.03, "feature_fraction": 0.8, "lambda_l2": 10.0,
                  "seed": SEED, "deterministic": True, "force_row_wise": True, "verbose": -1}
MAX_TREES = SETTINGS["max_trees"]
STOP_AFTER = 50                   # stop adding trees when validation loss has not improved for this many

# ---------------------------------------------------------------------------
# 1. Read the data and split it by year
# ---------------------------------------------------------------------------
# Read only the columns this run needs, to save memory.
needed = (["cell_id", "date", "year", "unit_code", SETTINGS["label"], SETTINGS["events"]]
          + list(SETTINGS["extra"].values()) + ["july4_window", "labor_day_weekend"]
          + [c for c in FEATURES if c not in LIGHTNING])
data = pd.read_parquet(PROCESSED / f"features_{REGION}.parquet", columns=list(dict.fromkeys(needed)))
if any(c in FEATURES for c in LIGHTNING):
    # Joined by row position, before any row is dropped (method choice 10).
    lightning = pd.read_parquet(PROCESSED / f"lightning_{REGION}.parquet")
    assert len(lightning) == len(data) and (lightning.cell_id.values == data.cell_id.values).all() \
        and (lightning.date.values == data.date.values).all(), "lightning rows do not match the feature table"
    for c in LIGHTNING:
        data[c] = lightning[c].values
    del lightning
print(f"Run '{RUN}'. Rows read: {len(data):,}. Features used: {len(FEATURES)}")
# Keep the years of the split. Every kept row must have a known label.
data = data[data.year.between(TRAIN_YEARS[0], TEST_YEARS[1])].reset_index(drop=True)
assert data[SETTINGS["label"]].notna().all(), "a row in the split years has no label"
print(f"Rows in the split years {TRAIN_YEARS[0]}-{TEST_YEARS[1]}: {len(data):,}")
assert data[FEATURES].notna().all().all(), "a feature has missing values"

is_train = data.year.between(*TRAIN_YEARS).values
is_valid = data.year.between(*VALID_YEARS).values
is_test = data.year.between(*TEST_YEARS).values
assert (is_train | is_valid | is_test).all() and not (is_train & is_valid).any() and not (is_valid & is_test).any()
y = data[SETTINGS["label"]].astype(int).values
events_column = SETTINGS["events"]
for name, mask in (("train", is_train), ("validation", is_valid), ("test", is_test)):
    print(f"    {name:<11s} {data.year[mask].min()}-{data.year[mask].max()}: {mask.sum():>9,} rows, "
          f"{y[mask].sum():>4,} with a fire event ({y[mask].mean():.4%})")

# The rows the models learn from (method choices 1 and 8).
if SAMPLE_SHARE < 1:
    draw = np.random.default_rng(SEED).random(len(data))
    fit_rows = is_train & ((y == 1) | (draw < SAMPLE_SHARE))
    fit_weight = np.where(y[fit_rows] == 1, 1.0, 1.0 / SAMPLE_SHARE)
    del draw
    print(f"Models learn from {fit_rows.sum():,} training rows: all {y[is_train].sum():,} with a fire and "
          f"{(fit_rows & (y == 0)).sum():,} of {(is_train & (y == 0)).sum():,} without one "
          f"({SAMPLE_SHARE:.0%}, each weighted {1 / SAMPLE_SHARE:.0f})")
else:
    fit_rows, fit_weight = is_train, None


def features(rows, for_logistic=False):
    """The model inputs for some rows (a mask or a slice). Logistic regression
    gets the logarithm of the long-tailed counts."""
    part = data.loc[rows, FEATURES] if not isinstance(rows, slice) else data.iloc[rows][FEATURES]
    if for_logistic:
        part = part.copy()
        part[LOG_FEATURES] = np.log1p(part[LOG_FEATURES])
    return part


def score_all(predict, for_logistic=False):
    """Scores for every row, CHUNK_ROWS at a time (method choice 9)."""
    out = np.empty(len(data))
    for start in range(0, len(data), CHUNK_ROWS):
        rows = slice(start, min(start + CHUNK_ROWS, len(data)))
        out[rows] = predict(features(rows, for_logistic))
    return out


scores = pd.DataFrame(index=data.index)

# ---------------------------------------------------------------------------
# 2. The three simple forecasts
# ---------------------------------------------------------------------------
# base_rate: the share of training rows with a fire event.
scores["base_rate"] = y[is_train].mean()

# erc_only: logistic regression on yesterday's ERC.
erc_model = LogisticRegression(C=1e6, max_iter=1000).fit(data.loc[fit_rows, ["erc_prev"]], y[fit_rows],
                                                         sample_weight=fit_weight)
scores["erc_only"] = erc_model.predict_proba(data[["erc_prev"]])[:, 1]

# historical_map: fire events near each cell in the training years, per cell-day.
cell_xy = data.loc[is_train].groupby("cell_id").size().rename("train_days").to_frame()
cell_xy["train_events"] = data.loc[is_train].groupby("cell_id")[events_column].sum().astype(float)
traits = pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet").set_index("cell_id")
cell_xy = cell_xy.join(traits[["x_m", "y_m"]])
tree = cKDTree(cell_xy[["x_m", "y_m"]].values)
near = tree.query_ball_point(cell_xy[["x_m", "y_m"]].values, r=MAP_RADIUS_KM * 1000)
events_near = np.array([cell_xy.train_events.values[i].sum() for i in near])
days_near = np.array([cell_xy.train_days.values[i].sum() for i in near])
# "+1" and "+ 1 / base rate" pull cells with little history toward the base rate,
# so no cell gets a probability of exactly zero.
base = y[is_train].mean()
cell_xy["map_rate"] = (events_near + 1) / (days_near + 1 / base)
scores["historical_map"] = data.cell_id.map(cell_xy.map_rate).values
print(f"historical_map: cells within {MAP_RADIUS_KM} km of each cell: median {np.median([len(i) for i in near]):.0f}. "
      f"Cell rates from {cell_xy.map_rate.min():.6f} to {cell_xy.map_rate.max():.6f}")

# ---------------------------------------------------------------------------
# 3. Logistic regression on all features (settings chosen on the validation year)
# ---------------------------------------------------------------------------
tuning = []
logistic_models = {}
X_fit, X_valid = features(fit_rows, for_logistic=True), features(is_valid, for_logistic=True)
for c in LOGISTIC_C:
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
    model.fit(X_fit, y[fit_rows], logisticregression__sample_weight=fit_weight)
    p = model.predict_proba(X_valid)[:, 1]
    logistic_models[c] = model
    tuning.append({"model": "logistic", "setting": f"C={c}", "validation_log_loss": log_loss(y[is_valid], p),
                   "validation_average_precision": average_precision_score(y[is_valid], p)})
best_c = min(LOGISTIC_C, key=lambda c: next(t["validation_log_loss"] for t in tuning if t["setting"] == f"C={c}"))
logistic = logistic_models[best_c]
scores["logistic"] = score_all(lambda part: logistic.predict_proba(part)[:, 1], for_logistic=True)
print(f"logistic: chose C={best_c}")
del X_fit, X_valid

# ---------------------------------------------------------------------------
# 4. LightGBM on all features (settings chosen on the validation year)
# ---------------------------------------------------------------------------
X_valid = features(is_valid)
train_set = lgb.Dataset(features(fit_rows), y[fit_rows], weight=fit_weight)
valid_set = lgb.Dataset(X_valid, y[is_valid], reference=train_set)
best = None
for grid in LIGHTGBM_GRID:
    booster = lgb.train({**LIGHTGBM_FIXED, **grid}, train_set, num_boost_round=MAX_TREES, valid_sets=[valid_set],
                        callbacks=[lgb.early_stopping(STOP_AFTER, verbose=False)])
    p = booster.predict(X_valid, num_iteration=booster.best_iteration)
    row = {"model": "lightgbm", "setting": f"leaves={grid['num_leaves']}, min_rows={grid['min_child_samples']}, "
                                           f"trees={booster.best_iteration}",
           "validation_log_loss": log_loss(y[is_valid], p),
           "validation_average_precision": average_precision_score(y[is_valid], p)}
    tuning.append(row)
    if best is None or row["validation_log_loss"] < best[0]:
        best = (row["validation_log_loss"], booster, row["setting"])
_, booster, best_setting = best
del X_valid, train_set, valid_set
scores["lightgbm"] = score_all(lambda part: booster.predict(part, num_iteration=booster.best_iteration))
print(f"lightgbm: chose {best_setting}")

tuning = pd.DataFrame(tuning)
tuning["chosen"] = tuning.setting.isin([f"C={best_c}", best_setting])
TABLES.mkdir(parents=True, exist_ok=True)
tuning.to_csv(TABLES / f"model_tuning_{RUN}.csv", index=False)
print(f"\nSettings tried on the validation year (wrote outputs/tables/model_tuning_{RUN}.csv):")
print(tuning.round(6).to_string(index=False))

MODELS = list(scores.columns)

# ---------------------------------------------------------------------------
# 5. Measures
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
tie_break = rng.random(len(data))     # one fixed random number per row, to break ties (method choice 5)


def capture_daily(labels, score, day, tie, percent):
    """Share of fire events that start in the top `percent` of cells of their day."""
    order = np.lexsort((tie, -score, day))                 # by day, then highest score first
    day_sorted = day[order]
    starts = np.flatnonzero(np.r_[True, day_sorted[1:] != day_sorted[:-1]])
    sizes = np.diff(np.r_[starts, len(day_sorted)])
    position = np.arange(len(day_sorted)) - np.repeat(starts, sizes)     # 0 = best cell of the day
    picked = position < np.repeat(np.ceil(sizes * percent / 100), sizes)
    return labels[order][picked].sum() / labels.sum()


def capture_overall(labels, score, tie, percent):
    """Share of fire events in the top `percent` of all cell-days."""
    order = np.lexsort((tie, -score))
    return labels[order][: int(np.ceil(len(score) * percent / 100))].sum() / labels.sum()


def measures(labels, score, day, tie):
    out = {"average_precision": average_precision_score(labels, score),
           "roc_auc": roc_auc_score(labels, score) if np.ptp(score) > 0 else 0.5,
           "brier": brier_score_loss(labels, score),
           "log_loss": log_loss(labels, score, labels=[0, 1]),
           "predicted_per_observed": score.sum() / labels.sum()}
    for pc in CAPTURE_PERCENTS:
        out[f"capture_daily_{pc}"] = capture_daily(labels, score, day, tie, pc)
    for pc in CAPTURE_PERCENTS:
        out[f"capture_overall_{pc}"] = capture_overall(labels, score, tie, pc)
    return out


day_number = data.date.values.astype("datetime64[D]").astype(int)
rows = []
# The train rows are scored too. A model that scores far better on its own
# training years than on later years has memorized noise ("overfitting").
is_test_holiday = is_test & ((data.july4_window == 1) | (data.labor_day_weekend == 1)).values
for split, mask in (("train", is_train), ("validation", is_valid), ("test", is_test), ("test_holiday_days", is_test_holiday)):
    for m in MODELS:
        rows.append({"split": split, "model": m, "rows": int(mask.sum()), "fire_events": int(y[mask].sum()),
                     **measures(y[mask], scores[m].values[mask], day_number[mask], tie_break[mask])})
metrics = pd.DataFrame(rows)

# Confidence intervals on the test years: resample whole days with replacement.
t_y, t_day, t_tie = y[is_test], day_number[is_test], tie_break[is_test]
t_scores = {m: scores[m].values[is_test] for m in MODELS}
days = np.unique(t_day)
rows_of_day = {d: np.flatnonzero(t_day == d) for d in days}
boot = {m: [] for m in MODELS}
print(f"\nResampling {len(days)} test days {N_BOOTSTRAP} times for confidence intervals ...")
for b in range(N_BOOTSTRAP):
    drawn = rng.choice(days, size=len(days), replace=True)
    idx = np.concatenate([rows_of_day[d] for d in drawn])
    new_day = np.repeat(np.arange(len(drawn)), [len(rows_of_day[d]) for d in drawn])   # a day drawn twice counts as two days
    if t_y[idx].sum() == 0:
        continue
    for m in MODELS:
        s = t_scores[m][idx]
        boot[m].append({"average_precision": average_precision_score(t_y[idx], s),
                        "capture_daily_10": capture_daily(t_y[idx], s, new_day, t_tie[idx], 10),
                        "capture_daily_20": capture_daily(t_y[idx], s, new_day, t_tie[idx], 20),
                        "capture_overall_10": capture_overall(t_y[idx], s, t_tie[idx], 10)})
boot = {m: pd.DataFrame(v) for m, v in boot.items()}
for col in ("average_precision", "capture_daily_10", "capture_daily_20", "capture_overall_10"):
    for m in MODELS:
        where = (metrics.split == "test") & (metrics.model == m)
        metrics.loc[where, f"{col}_low"] = boot[m][col].quantile(0.05)
        metrics.loc[where, f"{col}_high"] = boot[m][col].quantile(0.95)
metrics.to_csv(TABLES / f"model_metrics_{RUN}.csv", index=False)

show = ["model", "average_precision", "roc_auc", "capture_daily_5", "capture_daily_10", "capture_daily_20",
        "capture_overall_10", "brier", "predicted_per_observed"]
for split in ("train", "validation", "test", "test_holiday_days"):
    part = metrics[metrics.split == split]
    print(f"\n{split.upper()} years, {part.fire_events.iloc[0]} fire events (wrote outputs/tables/model_metrics_{RUN}.csv):")
    print(part[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
part = metrics[metrics.split == "test"].set_index("model")
print("\nTEST years, 90 percent confidence intervals:")
for m in MODELS:
    print(f"    {m:<15s} average precision {part.loc[m, 'average_precision']:.4f} "
          f"[{part.loc[m, 'average_precision_low']:.4f}, {part.loc[m, 'average_precision_high']:.4f}]   "
          f"fires in the top 10% of cells each day {part.loc[m, 'capture_daily_10']:.1%} "
          f"[{part.loc[m, 'capture_daily_10_low']:.1%}, {part.loc[m, 'capture_daily_10_high']:.1%}]")

# Lift: is a full model better than a simple one? Same resampled days for both,
# so the difference is a fair paired comparison.
lift = []
for full in ("logistic", "lightgbm"):
    for simple in ("erc_only", "historical_map"):
        for col in ("average_precision", "capture_daily_10", "capture_daily_20", "capture_overall_10"):
            diff = boot[full][col] - boot[simple][col]
            lift.append({"model": full, "against": simple, "measure": col,
                         "model_value": part.loc[full, col], "against_value": part.loc[simple, col],
                         "difference": part.loc[full, col] - part.loc[simple, col],
                         "difference_low": diff.quantile(0.05), "difference_high": diff.quantile(0.95),
                         "share_of_resamples_where_model_is_better": (diff > 0).mean()})
lift = pd.DataFrame(lift)
lift.to_csv(TABLES / f"model_lift_{RUN}.csv", index=False)
print(f"\nFull models against the simple ones, test years (wrote outputs/tables/model_lift_{RUN}.csv):")
print(lift.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

# ---------------------------------------------------------------------------
# 6. Calibration: do the probabilities mean what they say?
# ---------------------------------------------------------------------------
# Sort the test rows by predicted probability and cut them into 10 equal groups.
# In each group, compare the mean prediction with the observed fire rate.
calibration = []
for m in ("erc_only", "historical_map", "logistic", "lightgbm"):
    s = t_scores[m]
    group = pd.qcut(pd.Series(s).rank(method="first"), 10, labels=False)
    table = pd.DataFrame({"group": group, "predicted": s, "observed": t_y}).groupby("group").agg(
        rows=("observed", "size"), fire_events=("observed", "sum"),
        mean_predicted=("predicted", "mean"), observed_rate=("observed", "mean")).reset_index()
    table.insert(0, "model", m)
    calibration.append(table)
calibration = pd.concat(calibration)
calibration["group"] += 1
calibration.to_csv(TABLES / f"model_calibration_{RUN}.csv", index=False)
print(f"\nCalibration on the test years, 10 groups from lowest to highest score "
      f"(wrote outputs/tables/model_calibration_{RUN}.csv):")
for m in ("logistic", "lightgbm"):
    print(calibration[calibration.model == m].to_string(index=False, float_format=lambda v: f"{v:.6f}"))

# ---------------------------------------------------------------------------
# 7. Which inputs do the models use?
# ---------------------------------------------------------------------------
# Logistic: weight per feature after scaling, so the weights can be compared.
# A positive weight raises the fire probability.
# LightGBM "gain": how much each feature reduced the error, as a share of the total.
coef = logistic.named_steps["logisticregression"].coef_[0]
gain = booster.feature_importance(importance_type="gain", iteration=booster.best_iteration)
importance = pd.DataFrame({"feature": FEATURES, "logistic_weight_per_std": coef,
                           "lightgbm_gain_share": gain / gain.sum()})
importance = importance.sort_values("lightgbm_gain_share", ascending=False)
importance.to_csv(TABLES / f"model_feature_importance_{RUN}.csv", index=False)
print(f"\nFeature importance (wrote outputs/tables/model_feature_importance_{RUN}.csv):")
print(importance.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
weather_share = importance[importance.feature.isin(WEATHER)].lightgbm_gain_share.sum()
print(f"LightGBM gain by group: weather {weather_share:.1%}, "
      f"calendar {importance[importance.feature.isin(CALENDAR)].lightgbm_gain_share.sum():.1%}, "
      f"holidays {importance[importance.feature.isin(HOLIDAYS)].lightgbm_gain_share.sum():.1%}, "
      f"recreation {importance[importance.feature.isin(RECREATION)].lightgbm_gain_share.sum():.1%}, "
      f"holiday x place {importance[importance.feature.isin(HOLIDAY_X_PLACE)].lightgbm_gain_share.sum():.1%}, "
      f"recent weather {importance[importance.feature.isin(RECENT_WEATHER)].lightgbm_gain_share.sum():.1%}, "
      f"past fires {importance[importance.feature.isin(PAST_FIRES)].lightgbm_gain_share.sum():.1%}, "
      f"lightning {importance[importance.feature.isin(LIGHTNING)].lightgbm_gain_share.sum():.1%}, "
      f"cell traits {importance[importance.feature.isin(TRAITS)].lightgbm_gain_share.sum():.1%}")

# ---------------------------------------------------------------------------
# 8. Save the predictions and the model
# ---------------------------------------------------------------------------
# Step 11 reads "label" and "n_events" as the outcome of this run, whatever
# the label source. The extra columns are second outcomes.
predictions = data[["cell_id", "date", "year", "unit_code"]].copy()
predictions["label"] = y.astype("int8")
predictions["n_events"] = data[events_column].astype(int).values
for name, column in SETTINGS["extra"].items():
    predictions[name] = data[column].astype(int).values
predictions["split"] = np.select([is_train, is_valid], ["train", "validation"], "test")
for m in MODELS:
    predictions[f"p_{m}"] = scores[m].values.astype("float32")
predictions.to_parquet(PROCESSED / f"predictions_{RUN}.parquet", index=False)
(PROCESSED / "models").mkdir(exist_ok=True)
booster.save_model(PROCESSED / "models" / f"lightgbm_{RUN}.txt", num_iteration=booster.best_iteration)
print(f"\nWrote data/processed/predictions_{RUN}.parquet: {len(predictions):,} rows")
print(f"Wrote data/processed/models/lightgbm_{RUN}.txt")

# ---------------------------------------------------------------------------
# 9. Figures
# ---------------------------------------------------------------------------
colors = {"base_rate": "#999999", "erc_only": "#1b9e77", "historical_map": "#7570b3",
          "logistic": "#d95f02", "lightgbm": "#c00000"}
percents = np.arange(1, 101)
fig, ax = plt.subplots(figsize=(6.5, 5))
for m in MODELS:
    if m == "base_rate":
        continue
    ax.plot(percents, [capture_daily(t_y, t_scores[m], t_day, t_tie, pc) for pc in percents],
            color=colors[m], label=m, linewidth=1.8)
ax.plot([0, 100], [0, 1], color="#999999", linestyle="--", linewidth=1, label="random ranking")
ax.set_xlabel("Share of cells ranked highest each day (%)")
ax.set_ylabel("Share of fire events that start in those cells")
ax.set_title(f"Fire events captured, test years {TEST_YEARS[0]}-{TEST_YEARS[1]} ({int(t_y.sum())} events)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="lower right")
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / f"model_capture_{RUN}.png", dpi=160, bbox_inches="tight")
print(f"Wrote outputs/figures/model_capture_{RUN}.png")

fig, ax = plt.subplots(figsize=(5.5, 5))
for m in ("historical_map", "logistic", "lightgbm"):
    c = calibration[calibration.model == m]
    ax.plot(c.mean_predicted, c.observed_rate, marker="o", color=colors[m], label=m, linewidth=1.5)
top = max(calibration.mean_predicted.max(), calibration.observed_rate.max()) * 1.05
ax.plot([0, top], [0, top], color="#999999", linestyle="--", linewidth=1, label="perfect calibration")
ax.set_xlabel("Mean predicted probability in the group")
ax.set_ylabel("Observed fire rate in the group")
ax.set_title("Calibration on the test years (10 groups)")
ax.legend(frameon=False, loc="upper left")
fig.savefig(FIGURES / f"model_calibration_{RUN}.png", dpi=160, bbox_inches="tight")
print(f"Wrote outputs/figures/model_calibration_{RUN}.png")
