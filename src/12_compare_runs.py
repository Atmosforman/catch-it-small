"""Step 12: compare two model runs on the same test days.

WHAT THIS SCRIPT DOES
    It answers one question: does a change to the model (for example, new
    features) make the forecast or the staging plans better? It compares two
    runs of steps 09 and 11 that use the same label and the same test years.

    For each forecast model (logistic regression and LightGBM) it measures the
    difference between the two runs:
      - on all test days,
      - on the holiday test days only (July 3 to 5 and Labor Day weekend), and
      - for recorded-label runs, on lightning-caused fires only (added
        2026-11-25 for the lightning rule): the label is 1 only where a fire
        with cause "Natural" started; every other row counts as 0.
    Then it puts the two backtests (step 11) side by side.

    The region (pilot or statewide) is the first word of the run names.

    There is NO new model in this step. It reads saved predictions.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/12_compare_runs.py pilot_recorded pilot_recorded_holidays
    .venv/bin/python -I src/12_compare_runs.py statewide_recorded_stage2 statewide_recorded_stage2_lightning

    The first run is the baseline. The second run is the change. Statewide
    takes about 2 hours, most of it for the resamples.

INPUTS
    data/processed/predictions_<run>.parquet     (step 09) for both runs
    data/processed/features_<region>.parquet     (step 08) the holiday columns
    data/interim/fpa_fod_ca_matched.parquet      (step 05) fire causes, for the lightning subset
    outputs/tables/backtest_<run>.csv            (step 11) for both runs

OUTPUTS
    outputs/tables/compare_<new run>_vs_<base run>.csv            forecast measures, with paired intervals
    outputs/tables/compare_backtest_<new run>_vs_<base run>.csv   staging results side by side

HOW TO READ THE MEASURES (the same definitions as step 09)
    roc_auc              chance that a random fire row scores above a random
                         no-fire row. Higher is better.
    capture_daily_10     each day, the share of fires in the 10 percent of
                         cells ranked highest. This is what the staging plan
                         uses. Higher is better.
    capture_overall_10   the same over all cell-days. It also rewards knowing
                         which DAYS are risky. Higher is better.
    log_loss             how far the probabilities are from what happened.
                         Lower is better.
    predicted_fires      the sum of the probabilities: how many fires the
                         model expected. Compare with observed_fires.

    difference = new run minus base run. The interval is the middle 90 percent
    of N_BOOTSTRAP resamples of the test days (difference_low, _high). The
    middle 95 percent is also given (difference_low_95, _high_95), for the
    lightning rule. Both runs use the same resampled days, so the comparison
    is paired. "share_new_better" is the share of resamples in which the new
    run is better.

KNOWN LIMITS
    - The test years hold only a few holiday days (six per year), so the
      holiday-day intervals are wide.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
TABLES = ROOT / "outputs" / "tables"
MODELS = ["logistic", "lightgbm"]
N_BOOTSTRAP = 500
SEED = 15774
MAIN_MINUTES, MAIN_K_VALUES = 20, (5, 8, 10, 12, 20, 40)   # 8 and 12: grounded by step 10b
MAIN_PLAN_WEIGHT = "log_homes"    # as PLAN_WEIGHT in step 11 (main since 2026-11-23)

if len(sys.argv) != 3:
    raise SystemExit("Give two run names: the base run, then the new run. "
                     "Example: pilot_recorded pilot_recorded_holidays")
BASE, NEW = sys.argv[1], sys.argv[2]
REGION = BASE.split("_")[0]
assert REGION in ("pilot", "statewide") and NEW.split("_")[0] == REGION, "both runs must be of the same region"
RECORDED = BASE.split("_")[1] == "recorded"
if REGION == "statewide":
    MAIN_K_VALUES = (21, 42, 84)  # as FLEET_SIZES in step 11 (statewide: one shared fleet, K = 42)

# ---------------------------------------------------------------------------
# 1. Read both runs and check that they cover the same rows
# ---------------------------------------------------------------------------
keys = ["cell_id", "date"]
base = pd.read_parquet(PROCESSED / f"predictions_{BASE}.parquet")
new = pd.read_parquet(PROCESSED / f"predictions_{NEW}.parquet")
base, new = base[base.split == "test"].sort_values(keys), new[new.split == "test"].sort_values(keys)
assert len(base) == len(new) and (base[keys].values == new[keys].values).all(), "the runs have different test rows"
assert (base.label.values == new.label.values).all(), "the runs have different labels"

holidays = pd.read_parquet(PROCESSED / f"features_{REGION}.parquet", columns=keys + ["july4_window", "labor_day_weekend"])
base = base.merge(holidays, on=keys, how="left", validate="one_to_one")
is_holiday = ((base.july4_window == 1) | (base.labor_day_weekend == 1)).values
y = base.label.values
if RECORDED:
    # Lightning-caused fires: cell-days where a fire with cause "Natural" started.
    fires = pd.read_parquet(INTERIM / "fpa_fod_ca_matched.parquet", columns=["cell_id", "discovery", "NWCG_GENERAL_CAUSE"])
    fires = fires[fires.NWCG_GENERAL_CAUSE.eq("Natural")]
    natural = pd.DataFrame({"cell_id": fires.cell_id.values,
                            "date": pd.to_datetime(fires.discovery).dt.normalize().astype(base.date.dtype).values})
    natural = natural.drop_duplicates().assign(natural=1)
    base = base.merge(natural, on=keys, how="left", validate="one_to_one")
    y_natural = base.natural.fillna(0).astype(int).values
    assert (y_natural <= y).all(), "a lightning fire row is not a fire row"
day = base.date.values.astype("datetime64[D]").astype(int)
print(f"Comparing '{NEW}' with '{BASE}'. Test rows: {len(y):,}, fire rows: {int(y.sum())}. "
      f"Holiday days: {len(np.unique(day[is_holiday]))}, with {int(y[is_holiday].sum())} fire rows")

rng = np.random.default_rng(SEED)
tie = rng.random(len(y))       # fixed random numbers to break ties, shared by both runs


# ---------------------------------------------------------------------------
# 2. Measures (the same definitions as step 09)
# ---------------------------------------------------------------------------
def capture_daily(labels, score, days, ties, percent=10):
    order = np.lexsort((ties, -score, days))
    d = days[order]
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    sizes = np.diff(np.r_[starts, len(d)])
    position = np.arange(len(d)) - np.repeat(starts, sizes)
    return labels[order][position < np.repeat(np.ceil(sizes * percent / 100), sizes)].sum() / labels.sum()


def capture_overall(labels, score, ties, percent=10):
    order = np.lexsort((ties, -score))
    return labels[order][: int(np.ceil(len(score) * percent / 100))].sum() / labels.sum()


def measures(labels, score, days, ties):
    return {"roc_auc": roc_auc_score(labels, score),
            "capture_daily_10": capture_daily(labels, score, days, ties),
            "capture_overall_10": capture_overall(labels, score, ties),
            "log_loss": log_loss(labels, score, labels=[0, 1])}


LOWER_IS_BETTER = {"log_loss"}

# ---------------------------------------------------------------------------
# 3. Compare, on all test days and on holiday days
# ---------------------------------------------------------------------------
rows = []
everything = np.ones(len(y), bool)
subsets = [("all test days", everything, y), ("holiday days", is_holiday, y)]
if RECORDED and y_natural.sum() > 0:
    subsets.append(("lightning-caused fires", everything, y_natural))
for subset_name, mask, labels in subsets:
    sy, sday, stie = labels[mask], day[mask], tie[mask]
    unique_days = np.unique(sday)
    rows_of_day = {d: np.flatnonzero(sday == d) for d in unique_days}
    draws = [rng.choice(unique_days, size=len(unique_days), replace=True) for _ in range(N_BOOTSTRAP)]
    for m in MODELS:
        s_base, s_new = base[f"p_{m}"].values[mask], new[f"p_{m}"].values[mask]
        point_base, point_new = measures(sy, s_base, sday, stie), measures(sy, s_new, sday, stie)
        diffs = {k: [] for k in point_base}
        for drawn in draws:
            idx = np.concatenate([rows_of_day[d] for d in drawn])
            if sy[idx].sum() == 0:
                continue
            new_day = np.repeat(np.arange(len(drawn)), [len(rows_of_day[d]) for d in drawn])
            b = measures(sy[idx], s_base[idx], new_day, stie[idx])
            n = measures(sy[idx], s_new[idx], new_day, stie[idx])
            for k in diffs:
                diffs[k].append(n[k] - b[k])
        for k in point_base:
            d = np.array(diffs[k])
            better = (d < 0) if k in LOWER_IS_BETTER else (d > 0)
            rows.append({"days": subset_name, "model": m, "measure": k, "fire_rows": int(sy.sum()),
                         BASE: point_base[k], NEW: point_new[k], "difference": point_new[k] - point_base[k],
                         "difference_low": np.quantile(d, 0.05), "difference_high": np.quantile(d, 0.95),
                         "share_new_better": better.mean(),
                         "difference_low_95": np.quantile(d, 0.025), "difference_high_95": np.quantile(d, 0.975)})
        rows.append({"days": subset_name, "model": m, "measure": "predicted_fires (observed: %d)" % int(sy.sum()),
                     "fire_rows": int(sy.sum()), BASE: s_base.sum(), NEW: s_new.sum(),
                     "difference": s_new.sum() - s_base.sum()})
    print(f"    compared on {subset_name}", flush=True)

table = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
out = TABLES / f"compare_{NEW}_vs_{BASE}.csv"
table.to_csv(out, index=False)
print(f"\nForecast: new run minus base run (wrote {out.relative_to(ROOT)}):")
print(table.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.4f}"))

# ---------------------------------------------------------------------------
# 4. The two backtests side by side
# ---------------------------------------------------------------------------
missing = [run for run in (BASE, NEW) if not (TABLES / f"backtest_{run}.csv").exists()]
if missing:
    # The forecast part above is complete. The backtest part waits for step 11.
    raise SystemExit(f"\nNo backtest yet for {', '.join(missing)}. Run step 11 for it, then rerun this step "
                     "for the side-by-side backtest.")
backtests = []
for run in (BASE, NEW):
    b = pd.read_csv(TABLES / f"backtest_{run}.csv")
    b = b[(b.response_minutes == MAIN_MINUTES) & (b.drive_time == "road") & (b.plan_weight == MAIN_PLAN_WEIGHT)
          & b.policy.isin(MODELS + ["historical_map"]) & b.K.isin(MAIN_K_VALUES)]
    backtests.append(b.set_index(["policy", "K"]).within_reach.rename(run))
side = pd.concat(backtests, axis=1)
side["difference"] = side[NEW] - side[BASE]
out = TABLES / f"compare_backtest_{NEW}_vs_{BASE}.csv"
side.to_csv(out)
print(f"\nBacktest: fires within {MAIN_MINUTES} minutes, plan weight '{MAIN_PLAN_WEIGHT}' (wrote {out.relative_to(ROOT)}):")
print(side.to_string())
