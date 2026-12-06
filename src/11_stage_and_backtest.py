"""Step 11: choose where to stage engines, and replay the test years.

WHAT THIS SCRIPT DOES
    Part A, the staging model. Given a risk value for every cell on one day,
    it chooses where to put K mobile engines so that the most risk lies within
    the response time of an engine or a fire station. This is an optimization
    model, not a predictive model. It is solved exactly.

    Part B, one decision day. It solves the model for a single day of the test
    years and prints the plan, so a person can check it by hand.

    Part C, the backtest. It replays every day of the test years. For each
    staging POLICY it builds that day's plan from information available that
    morning, then counts how many of the day's real fire events started within
    reach. "Fire events" are those of the label the forecast was trained on
    (step 09). The policies differ only in the risk values they give the model:

      stations_only    no mobile engines. The floor.
      uniform          every cell has the same risk. Engines go where they
                       add the most covered homes, the same plan every day.
      historical_map   each cell's past fire rate. The same plan every day.
                       This is the "single seasonal plan".
      erc_only         yesterday's fire-danger index
      logistic         the logistic regression forecast (step 09)
      lightgbm         the LightGBM forecast (step 09)
      perfect          the day's real fire events. Impossible in practice.
                       The ceiling: the most any forecast could achieve.

    The question the backtest answers: does a daily forecast put engines in
    better places than a fixed plan?

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/11_stage_and_backtest.py              # recorded-wildfire label (the main run)
    .venv/bin/python -I src/11_stage_and_backtest.py satellite    # satellite label (kept for comparison)
    .venv/bin/python -I src/11_stage_and_backtest.py recorded holidays   # with holiday features
    .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2 statewide             # stage 3
    .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2_lightning statewide   # stage 3 with lightning
    .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2 statewide full        # stage 3, every row (cloud)
    Run step 09 with the same label, feature set, region and sample first.
    The fourth argument ("full") only picks step 09's every-row forecast
    (run name ending "_full"). The staging model is the same.

THE REGION (third argument, default "pilot")
    pilot       the four pilot units. Baseline K = 8 (choice 9).
    statewide   all of California (stage 3). One shared fleet of K = 42, all
                of CAL FIRE's surge engines (team lead, 2026-11-24), with the
                results reported for every unit (choice 10). About 40 minutes.

INPUTS (<run> = <region>_<label>, for example pilot_recorded)
    data/processed/predictions_<run>.parquet      (step 09) labels and forecasts per cell and day
    data/processed/drive_times_<region>.parquet   (step 10) minutes from each site and station to each cell
    data/processed/sites_<region>.parquet         (step 10) candidate staging sites
    data/processed/cell_traits_<region>.parquet   (step 08) homes near each cell

OUTPUTS
    outputs/tables/backtest_<run>.csv            fire events within reach, by policy, K and response time
    outputs/tables/backtest_vs_map_<run>.csv     each policy against the historical map (paired)
    outputs/tables/staging_day_<run>.csv         the plan of the one decision day
    outputs/figures/backtest_<run>.png           share of fire events within reach against K
    outputs/figures/staging_day_<run>.png        map of the decision day's plan
    data/processed/staging_plans_<run>.parquet   the daily plans of the lightgbm policy
    outputs/tables/backtest_by_unit_<run>.csv    at the baseline K: each CAL FIRE unit's fires,
                                                 fires within reach by policy, and the mean
                                                 number of engines staged in the unit per day

SECOND OUTCOMES (recorded run only)
    The backtest also counts, for the same plans:
      n_events_10ac        recorded wildfires that reached 10 acres or more
      satellite_n_events   satellite fire events: fires that grew large
                           enough for a satellite to see
    The plans never see these. They show whether the plans also reach the
    fires that grow.

THE STAGING MODEL (a "maximal covering" model)
    Sets       cells i. candidate sites j.
    Data       r_i   risk of cell i today = forecast probability x weight
               f_i   1 if a fire station reaches cell i in time, else 0
               a_ij  1 if an engine at site j reaches cell i in time, else 0
               K     number of mobile engines
    Decide     x_j   1 if an engine is staged at site j, else 0
               y_i   1 if cell i is within reach of a station or a staged engine
    Maximize   sum of r_i * y_i
    Subject to y_i <= f_i + sum over j of a_ij * x_j      (a cell counts only if something reaches it)
               sum of x_j <= K                            (fleet size)
               at most one engine per site
    Cells that a station already reaches add the same amount to every plan, so
    the solver only works on the cells that stations do not reach.

METHOD CHOICES A REVIEWER SHOULD KNOW
    1. PLAN WEIGHT. w_i = 1 + log(1 + homes within 10 km of the cell)
       (team lead, 2026-11-23; PLAN_WEIGHT = "log_homes"). A fire near many
       homes counts for more, but a cell with 10 times the homes counts about
       2.3 points more, not 10 times more. The weight shapes the PLAN. The
       handoff weight, 1 + homes, was the main weight until 2026-11-23. It
       reached 9 fewer fires at K = 8 and is now a sensitivity (choice 8).
       The backtest reports plain counts of fire events and counts weighted
       by 1 + homes (the "homes-weighted" share). That outcome measure did
       not change with the plan weight.
    2. Forecasts are used as they come from step 09. Only training-year
       information goes into them, so no plan sees the future.
    3. The decision day of part B is chosen by a fixed rule written before any
       plan was computed: the test day with the most fire events (the earliest
       one if several tie). It is a worked example, not evidence. Evidence
       comes from part C.
    4. The staging area is the whole pilot region (four CAL FIRE units), with
       one shared fleet of K engines. Staging for a single unit is a setting
       (STAGING_UNITS).
    5. Drive times are road times (step 10). The straight-line fallback is
       run once as a sensitivity. Plans built with other weights are also
       run once as a sensitivity (choice 8).
    6. The model is solved exactly with the HiGHS solver through SciPy.
    7. Confidence intervals come from resampling the test days with
       replacement, N_BOOTSTRAP times, with a fixed seed.
    9. FLEET SIZE (team lead, 2026-11-23). The baseline K comes from CAL
       FIRE's 2026-27 budget (step 10b): K = 8, the region's share of the
       42 surge engines by its share of state stations. K = 12 (by share of
       fires) is the grounded upper value. K = 20 and 40 are upside: what a
       larger future budget could buy. The upside table gives each larger
       K's extra fires over the baseline, per engine and per season, with a
       rough cost per year. Before 2026-11-23 the baseline was K = 10.
    8. PLAN-WEIGHT SENSITIVITY at K = MAIN_K: plans built with no weight
       ("none") and with the handoff weight w_i = 1 + homes within 10 km
       ("homes"). The backtest counts fires the same way for every setting.
   10. STATEWIDE (stage 3; team lead, 2026-11-24). One shared fleet of
       K = 42 engines covers the whole state: the plan may put engines in any
       unit. K = 21 (half) and K = 84 (double) show how the result changes
       with the fleet; they are not grounded in the budget. The by-unit table
       splits the result of the same shared plans by the unit of each fire's
       cell. A staging site belongs to the unit of its nearest study cell.

KNOWN LIMITS
    - An engine is treated as available all day at its site. One engine can
      "cover" several fires on the same day.
    - Reaching a cell within the response time is counted as success. Fire
      size and containment are not modeled.
    - The label limits in docs/Known Limitations - Labels.md apply.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, eye, hstack, vstack
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

LABEL = sys.argv[1] if len(sys.argv) > 1 else "recorded"    # must match the step 09 run
FEATURE_SET = sys.argv[2] if len(sys.argv) > 2 else "base"  # must match the step 09 run
REGION = sys.argv[3] if len(sys.argv) > 3 else "pilot"      # must match the step 09 run
if REGION not in ("pilot", "statewide"):
    raise SystemExit(f"Unknown region '{REGION}'. Use pilot or statewide")
SAMPLE = sys.argv[4] if len(sys.argv) > 4 else "sample"     # must match the step 09 run
if SAMPLE not in ("sample", "full") or (SAMPLE == "full" and REGION != "statewide"):
    raise SystemExit("The fourth argument is 'sample' or 'full', and 'full' is for statewide only")
RUN = f"{REGION}_{LABEL}" + ("" if FEATURE_SET == "base" else f"_{FEATURE_SET}") + ("_full" if SAMPLE == "full" else "")
SECOND_OUTCOMES = ["n_events_10ac", "satellite_n_events"]   # used when the predictions hold them
STAGING_UNITS = None              # None = the whole region. Or a list such as ["TCU"] (method choice 4)
# Values of K (method choice 9). Option A: the engines come from other units.
#   GROUNDED_K  from CAL FIRE's 2026-27 budget (step 10b): the region's share
#               of the 42 statewide surge engines, by its share of state
#               stations (8, the preferred basis) or of summer fires (12).
#   MAIN_K      the baseline: the station-based grounded value. The decision
#               day, the sensitivity runs and the upside table use it.
#   UPSIDE_K    larger fleets a future budget could fund. They show how much
#               more a bigger fleet would reach, not today's situation.
#   5 and 10 are kept from the handoff's test values for comparison.
GROUNDED_K = (8, 12)
MAIN_K = 8
UPSIDE_K = (20, 40)
FLEET_SIZES = tuple(sorted({5, 10, *GROUNDED_K, *UPSIDE_K}))
if REGION == "statewide":         # method choice 10: all 42 surge engines, one shared fleet
    GROUNDED_K = (42,)
    MAIN_K = 42
    UPSIDE_K = (84,)
    FLEET_SIZES = (21, 42, 84)
# Rough cost scale for the upside table, from the same budget (page 52):
# "$32.6 million ... to add 13 additional year-round engines". About $2.5
# million per engine per year, staffed all year. Surge engines staffed only on
# dangerous days would cost less, so this is an upper bound.
COST_PER_ENGINE_YEAR_MUSD = 32.6 / 13
MAIN_MINUTES = 20                 # the project's response time
OTHER_MINUTES = (15, 30)          # sensitivity, run at MAIN_K
N_BOOTSTRAP = 1000
SEED = 15774
FORECAST_POLICIES = ["erc_only", "logistic", "lightgbm"]
POLICIES = ["stations_only", "uniform", "historical_map"] + FORECAST_POLICIES + ["perfect"]

# ---------------------------------------------------------------------------
# 1. Read the data
# ---------------------------------------------------------------------------
pred = pd.read_parquet(PROCESSED / f"predictions_{RUN}.parquet")
test = pred[pred.split == "test"]
traits = pd.read_parquet(PROCESSED / f"cell_traits_{REGION}.parquet").set_index("cell_id")
if STAGING_UNITS:
    traits = traits[traits.unit_code.isin(STAGING_UNITS)]
    test = test[test.cell_id.isin(traits.index)]
cell_ids = np.sort(traits.index.values)
days = np.sort(test.date.unique())
n_cells, n_days = len(cell_ids), len(days)
# CAL FIRE unit of each cell, for the by-unit table (method choice 10).
units, unit_idx = np.unique(traits.loc[cell_ids, "unit_code"].astype(str).values, return_inverse=True)
# Plan weights (method choices 1 and 8). PLAN_WEIGHT is the main one; the
# others are run once as a sensitivity. homes_weight also weights the outcome
# count ("homes-weighted share"), whatever weight the plan uses.
homes = traits.loc[cell_ids, "housing_units_10km"].values
homes_weight = 1 + homes
PLAN_WEIGHTS = {"log_homes": 1 + np.log1p(homes), "homes": homes_weight, "none": np.ones(n_cells)}
PLAN_WEIGHT = "log_homes"
weight = PLAN_WEIGHTS[PLAN_WEIGHT]


def day_by_cell(column):
    """Turn one column of the test rows into a table: one row per day, one column per cell."""
    wide = test.pivot(index="date", columns="cell_id", values=column).loc[days, cell_ids]
    return wide.values.astype(float)


events = day_by_cell("n_events")                      # real fire events (the outcome)
second = {name: day_by_cell(name) for name in SECOND_OUTCOMES if name in test.columns}
print(f"Run '{RUN}'. Second outcomes: {', '.join(f'{n} ({int(v.sum())})' for n, v in second.items()) or 'none'}")
print(f"Test days: {n_days}. Study cells: {n_cells:,}. Fire events: {int(events.sum())} "
      f"on {int((events.sum(axis=1) > 0).sum())} days. Plan weight '{PLAN_WEIGHT}' per cell: "
      f"{weight.min():,.1f} to {weight.max():,.1f}")
risk_inputs = {"uniform": np.ones((1, n_cells)),                                  # same every day
               "historical_map": day_by_cell("p_historical_map")[:1],             # same every day
               "perfect": events}
for m in FORECAST_POLICIES:
    risk_inputs[m] = day_by_cell(f"p_{m}")

times = pd.read_parquet(PROCESSED / f"drive_times_{REGION}.parquet")
times = times[times.cell_id.isin(cell_ids)]
sites = pd.read_parquet(PROCESSED / f"sites_{REGION}.parquet")
site_ids = sites.source_id.values
cell_pos = pd.Series(np.arange(n_cells), index=cell_ids)
site_pos = pd.Series(np.arange(len(site_ids)), index=site_ids)
print(f"Candidate sites: {len(site_ids):,}. Drive-time pairs read: {len(times):,}")
# A site belongs to the unit of its nearest study cell (method choice 10).
_, nearest_cell = cKDTree(traits.loc[cell_ids, ["x_m", "y_m"]].values).query(sites[["x_m", "y_m"]].values)
site_unit_idx = unit_idx[nearest_cell]


# ---------------------------------------------------------------------------
# 2. The staging model
# ---------------------------------------------------------------------------
class Coverage:
    """Who reaches which cell within `minutes`, by road time or by the fallback."""

    def __init__(self, minutes, column="road_minutes"):
        within = times[times[column] <= minutes]
        st = within[within.source_type == "station"]
        self.fixed = np.zeros(n_cells, bool)                       # f_i
        self.fixed[cell_pos[st.cell_id.unique()].values] = True
        si = within[within.source_type == "site"]
        self.reach = csr_matrix((np.ones(len(si)), (cell_pos[si.cell_id].values, site_pos[si.source_id].values)),
                                shape=(n_cells, len(site_ids)))    # a_ij
        # The solver only needs the cells that no station reaches but some site does.
        self.open_cells = np.flatnonzero(~self.fixed & (self.reach.sum(axis=1).A1 > 0))
        self.a = self.reach[self.open_cells]
        self.useful_sites = np.flatnonzero(self.a.sum(axis=0).A1 > 0)
        self.a = self.a[:, self.useful_sites]

    def solve(self, risk, k):
        """Return the staged sites (positions in site_ids) that cover the most risk with k engines."""
        r = risk[self.open_cells]
        if k == 0 or r.sum() <= 0:
            return np.array([], dtype=int)
        n_y, n_x = self.a.shape
        # Variables: first the x_j (sites), then the y_i (cells).
        # SciPy minimizes, so the objective is minus the covered risk. The
        # risks are scaled to sum to 1, which keeps the numbers well behaved.
        cost = np.r_[np.zeros(n_x), -r / r.sum()]
        link = hstack([-self.a, eye(n_y)])                       # y_i - sum_j a_ij x_j <= 0
        budget = csr_matrix(np.r_[np.ones(n_x), np.zeros(n_y)])  # sum_j x_j <= k
        result = milp(cost, integrality=np.r_[np.ones(n_x), np.zeros(n_y)], bounds=Bounds(0, 1),
                      constraints=LinearConstraint(vstack([link, budget]), -np.inf, np.r_[np.zeros(n_y), k]))
        assert result.success, f"the solver failed: {result.message}"
        return self.useful_sites[result.x[:n_x] > 0.5]

    def covered(self, staged):
        """True for every cell within reach of a station or a staged engine."""
        out = self.fixed.copy()
        if len(staged):
            out |= self.reach[:, staged].sum(axis=1).A1 > 0
        return out


main = Coverage(MAIN_MINUTES)
print(f"\nAt {MAIN_MINUTES} minutes: stations reach {main.fixed.sum():,} of {n_cells:,} cells. "
      f"Of the other {(~main.fixed).sum():,}, a site can reach {len(main.open_cells):,}. Useful sites: {len(main.useful_sites):,}")

# ---------------------------------------------------------------------------
# 3. Part B: one decision day, to check by hand
# ---------------------------------------------------------------------------
per_day_events = events.sum(axis=1)
d0 = int(np.argmax(per_day_events))                   # first day with the most events (method choice 3)
day0 = pd.Timestamp(days[d0])
print(f"\nDECISION DAY (fixed rule: the test day with the most fire events): {day0.date()}, "
      f"{int(per_day_events[d0])} fire events, K = {MAIN_K}, {MAIN_MINUTES} minutes")
rows = []
for policy in POLICIES:
    if policy == "stations_only":
        staged = np.array([], dtype=int)
    else:
        r = risk_inputs[policy]
        staged = main.solve(r[d0 if len(r) > 1 else 0] * weight, MAIN_K)
    cov = main.covered(staged)
    rows.append({"policy": policy, "engines_staged": len(staged),
                 "cells_within_reach": int(cov.sum()),
                 "homes_weight_within_reach_share": homes_weight[cov].sum() / homes_weight.sum(),
                 "fire_events": int(events[d0].sum()),
                 "fire_events_within_reach": int(events[d0][cov].sum()),
                 "staged_sites": " ".join(site_ids[staged])})
day_table = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
day_table.to_csv(TABLES / f"staging_day_{RUN}.csv", index=False)
print(day_table.drop(columns="staged_sites").to_string(index=False, formatters={"homes_weight_within_reach_share": "{:.1%}".format}))

# Hand check of the lightgbm plan: every staged site must reach at least one
# cell that no station reaches, and the plan must not exceed K.
staged0 = main.solve(risk_inputs["lightgbm"][d0] * weight, MAIN_K)
gain = [(~main.fixed & (main.reach[:, [j]].toarray().ravel() > 0)).sum() for j in staged0]
print(f"lightgbm plan: {len(staged0)} sites. Cells each site adds beyond the stations: {gain}")
assert len(staged0) <= MAIN_K and min(gain) > 0

fig, ax = plt.subplots(figsize=(7.5, 8.5))
lat, lon = traits.loc[cell_ids, "lat"].values, traits.loc[cell_ids, "lon"].values
cov0 = main.covered(staged0)
added = cov0 & ~main.fixed
ax.scatter(lon[main.fixed], lat[main.fixed], s=9, c="#c6dbef", marker="s", linewidths=0, label=f"reached by a station ({main.fixed.sum():,} cells)")
ax.scatter(lon[~cov0], lat[~cov0], s=9, c="#e0e0e0", marker="s", linewidths=0, label=f"not reached ({(~cov0).sum():,})")
ax.scatter(lon[added], lat[added], s=9, c="#fdae6b", marker="s", linewidths=0, label=f"added by staged engines ({added.sum():,})")
ax.scatter(sites.lon.values[staged0], sites.lat.values[staged0], s=70, c="#c00000", marker="*", linewidths=0, label=f"staged engine ({len(staged0)})")
fire = events[d0] > 0
ax.scatter(lon[fire], lat[fire], s=60, facecolors="none", edgecolors="black", linewidths=1.5, label=f"fire event that day ({int(events[d0].sum())})")
ax.set_title(f"Staging plan for {day0.date()} from the lightgbm forecast (K = {MAIN_K}, {MAIN_MINUTES} min)")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.set_aspect(1 / np.cos(np.radians(38)))
FIGURES.mkdir(parents=True, exist_ok=True)
fig.savefig(FIGURES / f"staging_day_{RUN}.png", dpi=160, bbox_inches="tight")
print(f"Wrote outputs/figures/staging_day_{RUN}.png")

# ---------------------------------------------------------------------------
# 4. Part C: the backtest
# ---------------------------------------------------------------------------
event_weight = events * homes_weight    # fire events weighted by nearby homes (outcome measure, not the plan weight)


def replay(cov_model, policy, k, plan_weight=None):
    """Build the plan for every test day and count the fire events within reach.

    plan_weight is the weight the PLAN uses (default: PLAN_WEIGHT).
    Returns per-day arrays: events within reach, weighted events within reach,
    the list of staged sites, and the second outcomes within reach. It also
    keeps the events within reach per day and unit in replay.by_unit.
    """
    plan_weight = weight if plan_weight is None else plan_weight
    r = risk_inputs.get(policy)
    hit, hit_w, plans = np.zeros(n_days), np.zeros(n_days), []
    hit_second = {name: np.zeros(n_days) for name in second}
    replay.by_unit = np.zeros((n_days, len(units)))
    fixed_plan = None
    for d in range(n_days):
        if policy == "stations_only":
            staged = np.array([], dtype=int)
        elif len(r) == 1:                                # the same plan every day: solve once
            if fixed_plan is None:
                fixed_plan = cov_model.solve(r[0] * plan_weight, k)
            staged = fixed_plan
        else:
            staged = cov_model.solve(r[d] * plan_weight, k)
        cov = cov_model.covered(staged)
        hit[d], hit_w[d] = events[d][cov].sum(), event_weight[d][cov].sum()
        replay.by_unit[d] = np.bincount(unit_idx, weights=events[d] * cov, minlength=len(units))
        for name, outcome in second.items():
            hit_second[name][d] = outcome[d][cov].sum()
        plans.append(staged)
    return hit, hit_w, plans, hit_second


def second_columns(hit_second):
    """Result columns for the second outcomes: total and within reach."""
    out = {}
    for name, hits in hit_second.items():
        out[f"{name}_total"] = int(second[name].sum())
        out[f"{name}_within_reach"] = int(hits.sum())
    return out


runs = [(MAIN_MINUTES, "road_minutes", k) for k in FLEET_SIZES]
runs += [(m, "road_minutes", MAIN_K) for m in OTHER_MINUTES]
runs += [(MAIN_MINUTES, "line_minutes", MAIN_K)]
rng = np.random.default_rng(SEED)
draws = rng.integers(0, n_days, size=(N_BOOTSTRAP, n_days))      # the same resampled days for every policy
total, total_w = events.sum(axis=1), event_weight.sum(axis=1)
results, versus, lightgbm_plans = [], [], None
main_hits = {}                    # (K, policy) -> fires within reach per day, main setting only (for the upside table)
unit_hits, unit_plans = {}, {}    # policy -> per day and unit, and the daily plans, at MAIN_K (by-unit table)
for minutes, column, k in runs:
    cov_model = main if (minutes, column) == (MAIN_MINUTES, "road_minutes") else Coverage(minutes, column)
    per_policy = {}
    for policy in POLICIES:
        hit, hit_w, plans, hit_second = replay(cov_model, policy, k)
        per_policy[policy] = (hit, hit_w)
        if (minutes, column) == (MAIN_MINUTES, "road_minutes"):
            main_hits[(k, policy)] = hit
            if k == MAIN_K:
                unit_hits[policy], unit_plans[policy] = replay.by_unit, plans
        if (minutes, column, k, policy) == (MAIN_MINUTES, "road_minutes", MAIN_K, "lightgbm"):
            lightgbm_plans = plans
        share_boot = hit[draws].sum(axis=1) / total[draws].sum(axis=1)
        distinct = len({tuple(sorted(p)) for p in plans})
        results.append({"response_minutes": minutes, "drive_time": "road" if column == "road_minutes" else "fallback",
                        "K": 0 if policy == "stations_only" else k, "policy": policy,
                        "fire_events": int(total.sum()), "within_reach": int(hit.sum()),
                        "share_within_reach": hit.sum() / total.sum(),
                        "share_low": np.quantile(share_boot, 0.05), "share_high": np.quantile(share_boot, 0.95),
                        "weighted_share_within_reach": hit_w.sum() / total_w.sum(),
                        "distinct_plans": distinct, **second_columns(hit_second)})
    # Paired comparison with the historical map: same resampled days for both.
    base_hit, base_w = per_policy["historical_map"]
    for policy in FORECAST_POLICIES + ["uniform", "perfect"]:
        hit, hit_w = per_policy[policy]
        diff = (hit[draws].sum(axis=1) - base_hit[draws].sum(axis=1)) / total[draws].sum(axis=1)
        versus.append({"response_minutes": minutes, "drive_time": "road" if column == "road_minutes" else "fallback", "K": k,
                       "policy": policy, "events_within_reach": int(hit.sum()), "historical_map_within_reach": int(base_hit.sum()),
                       "difference_in_events": int(hit.sum() - base_hit.sum()),
                       "difference_in_share": (hit.sum() - base_hit.sum()) / total.sum(),
                       "difference_low": np.quantile(diff, 0.05), "difference_high": np.quantile(diff, 0.95),
                       "share_of_resamples_where_policy_is_better": (diff > 0).mean(),
                       "share_of_resamples_where_map_is_better": (diff < 0).mean()})
    print(f"    replayed {minutes} minutes, {column}, K = {k}", flush=True)

# Sensitivity: plans built with OTHER weights (method choice 8).
#   homes  1 + homes within 10 km (the handoff weight, main until 2026-11-23).
#          It ranges from 1 to tens of thousands, while the forecasts differ
#          between cells by a factor of about 10. So it can decide the plan
#          almost alone.
#   none   every cell counts the same: the forecasts are the only input.
# Every result still counts fires the same way, so the settings compare fairly.
ALT_WEIGHTS = {name: w for name, w in PLAN_WEIGHTS.items() if name != PLAN_WEIGHT}
no_weight = []
for weight_name, alt_weight in ALT_WEIGHTS.items():
    for policy in POLICIES:
        hit, hit_w, plans, hit_second = replay(main, policy, MAIN_K, plan_weight=alt_weight)
        share_boot = hit[draws].sum(axis=1) / total[draws].sum(axis=1)
        no_weight.append({"response_minutes": MAIN_MINUTES, "drive_time": "road", "K": 0 if policy == "stations_only" else MAIN_K,
                          "policy": policy, "fire_events": int(total.sum()), "within_reach": int(hit.sum()),
                          "share_within_reach": hit.sum() / total.sum(),
                          "share_low": np.quantile(share_boot, 0.05), "share_high": np.quantile(share_boot, 0.95),
                          "weighted_share_within_reach": hit_w.sum() / total_w.sum(),
                          "distinct_plans": len({tuple(sorted(p)) for p in plans}), "plan_weight": weight_name,
                          **second_columns(hit_second)})
    print(f"    replayed plan weight '{weight_name}', K = {MAIN_K}", flush=True)
no_weight = pd.DataFrame(no_weight)

results, versus = pd.DataFrame(results), pd.DataFrame(versus)
results["plan_weight"] = PLAN_WEIGHT
results = pd.concat([results, no_weight], ignore_index=True)
results.to_csv(TABLES / f"backtest_{RUN}.csv", index=False)
versus.to_csv(TABLES / f"backtest_vs_map_{RUN}.csv", index=False)

# Upside of a larger fleet (method choice 9): for each policy, the fires a
# larger K reaches beyond the baseline K, with a paired interval (the same
# resampled days for both fleet sizes), per extra engine and per season.
n_seasons = len({pd.Timestamp(d).year for d in days})
upside = []
for policy in ["historical_map", "uniform", "logistic", "lightgbm", "perfect"]:
    base_hit = main_hits[(MAIN_K, policy)]
    for k in [k for k in FLEET_SIZES if k > MAIN_K]:
        hit = main_hits[(k, policy)]
        gain_boot = hit[draws].sum(axis=1) - base_hit[draws].sum(axis=1)
        gain = int(hit.sum() - base_hit.sum())
        extra = k - MAIN_K
        upside.append({"policy": policy, "baseline_K": MAIN_K, "K": k, "extra_engines": extra,
                       "kind": "grounded" if k in GROUNDED_K else ("upside" if k in UPSIDE_K else "handoff test value"),
                       "within_reach_baseline": int(base_hit.sum()), "within_reach": int(hit.sum()),
                       "extra_fires_reached": gain,
                       "extra_fires_low": np.quantile(gain_boot, 0.05), "extra_fires_high": np.quantile(gain_boot, 0.95),
                       "extra_fires_per_season": gain / n_seasons,
                       "extra_fires_per_engine": gain / extra,
                       "rough_cost_musd_per_year": extra * COST_PER_ENGINE_YEAR_MUSD})
upside = pd.DataFrame(upside)
upside.to_csv(TABLES / f"backtest_upside_{RUN}.csv", index=False)

# By unit (method choice 10): the same shared plans at MAIN_K, split by the
# unit of each fire's cell, plus where the engines went.
unit_events = np.bincount(unit_idx, weights=events.sum(axis=0), minlength=len(units))
by_unit = pd.DataFrame({"unit_code": units, "study_cells": np.bincount(unit_idx, minlength=len(units)),
                        "fire_events": unit_events.astype(int)})
for policy in POLICIES:
    by_unit[f"within_reach_{policy}"] = unit_hits[policy].sum(axis=0).astype(int)
for policy in POLICIES:
    if policy != "stations_only":
        staged_units = np.concatenate([site_unit_idx[p] for p in unit_plans[policy]] or [np.array([], int)])
        by_unit[f"engines_per_day_{policy}"] = np.bincount(staged_units, minlength=len(units)) / n_days
by_unit["lightgbm_minus_map"] = by_unit.within_reach_lightgbm - by_unit.within_reach_historical_map
by_unit["lightgbm_minus_stations_only"] = by_unit.within_reach_lightgbm - by_unit.within_reach_stations_only
by_unit.insert(0, "K", MAIN_K)
by_unit.to_csv(TABLES / f"backtest_by_unit_{RUN}.csv", index=False)
assert by_unit.fire_events.sum() == int(total.sum())
assert by_unit.within_reach_lightgbm.sum() == int(main_hits[(MAIN_K, "lightgbm")].sum())

percent = "{:.1%}".format
share_cols = {c: percent for c in ("share_within_reach", "share_low", "share_high", "weighted_share_within_reach")}
second_cols = [f"{name}_within_reach" for name in second]     # empty for the satellite run
print(f"\nBACKTEST, {pd.Timestamp(days[0]).year}-{pd.Timestamp(days[-1]).year}: fire events that started within reach of a station or a staged engine "
      f"(wrote outputs/tables/backtest_{RUN}.csv)")
main_rows = results[(results.response_minutes == MAIN_MINUTES) & (results.drive_time == "road") & (results.plan_weight == PLAN_WEIGHT)]
for k in FLEET_SIZES:
    print(f"\n  {MAIN_MINUTES} minutes, road times, K = {k}:")
    part = main_rows[(main_rows.K == k) | (main_rows.policy == "stations_only")].drop_duplicates(["policy"])
    print(part[["policy", "within_reach", "share_within_reach", "share_low", "share_high",
                "weighted_share_within_reach", "distinct_plans"] + second_cols].to_string(index=False, formatters=share_cols))
print(f"\n  Sensitivity at K = {MAIN_K}:")
other = results[((results.response_minutes != MAIN_MINUTES) | (results.drive_time != "road")) & (results.plan_weight == PLAN_WEIGHT)]
print(other[["response_minutes", "drive_time", "policy", "within_reach", "share_within_reach",
             "weighted_share_within_reach"] + second_cols].to_string(index=False, formatters=share_cols))
print(f"\n  Plans built with other weights, K = {MAIN_K}, {MAIN_MINUTES} minutes, road times:")
print(no_weight[["plan_weight", "policy", "within_reach", "share_within_reach", "share_low", "share_high",
                 "weighted_share_within_reach", "distinct_plans"] + second_cols].to_string(index=False, formatters=share_cols))
print(f"\nEach policy against the historical map, same resampled days (wrote outputs/tables/backtest_vs_map_{RUN}.csv):")
v = versus[(versus.response_minutes == MAIN_MINUTES) & (versus.drive_time == "road")]
print(v.drop(columns=["response_minutes", "drive_time"]).to_string(index=False, formatters={
    c: percent for c in ("difference_in_share", "difference_low", "difference_high",
                         "share_of_resamples_where_policy_is_better", "share_of_resamples_where_map_is_better")}))
print(f"\nUpside of a larger fleet over the baseline K = {MAIN_K}, {MAIN_MINUTES} minutes, road times "
      f"({n_seasons} test seasons; cost is a rough upper bound at ${COST_PER_ENGINE_YEAR_MUSD:.1f} million per "
      f"year-round engine; wrote outputs/tables/backtest_upside_{RUN}.csv):")
print(upside.drop(columns=["baseline_K"]).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
print(f"\nBy CAL FIRE unit, shared fleet K = {MAIN_K}, {MAIN_MINUTES} minutes, road times "
      f"(wrote outputs/tables/backtest_by_unit_{RUN}.csv):")
print(by_unit[["unit_code", "study_cells", "fire_events", "within_reach_stations_only", "within_reach_historical_map",
               "within_reach_lightgbm", "lightgbm_minus_map", "engines_per_day_historical_map",
               "engines_per_day_lightgbm"]].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

# The daily plans of the lightgbm policy, for later inspection.
plan_rows = [{"date": days[d], "source_id": site_ids[j]} for d, staged in enumerate(lightgbm_plans) for j in staged]
pd.DataFrame(plan_rows).to_parquet(PROCESSED / f"staging_plans_{RUN}.parquet", index=False)
print(f"\nWrote data/processed/staging_plans_{RUN}.parquet: {len(plan_rows):,} rows (lightgbm, K = {MAIN_K})")

# ---------------------------------------------------------------------------
# 5. Figure: share of fire events within reach against the fleet size
# ---------------------------------------------------------------------------
colors = {"uniform": "#999999", "historical_map": "#7570b3", "erc_only": "#1b9e77", "logistic": "#d95f02",
          "lightgbm": "#c00000", "perfect": "#000000"}
fig, ax = plt.subplots(figsize=(6.5, 5))
# Shaded band: the fleet sizes grounded in CAL FIRE's budget. Right of it: upside.
if len(GROUNDED_K) > 1:
    ax.axvspan(min(GROUNDED_K), max(GROUNDED_K), color="#fdd49e", alpha=0.5, label="grounded K (budget)")
else:
    ax.axvline(GROUNDED_K[0], color="#fdae6b", linewidth=6, alpha=0.5, label="grounded K (budget)")
floor = main_rows[main_rows.policy == "stations_only"].share_within_reach.iloc[0]
ax.axhline(floor, color="#08519c", linestyle=":", linewidth=1.5, label="stations_only")
for policy, color in colors.items():
    part = main_rows[main_rows.policy == policy].sort_values("K")
    ax.plot(part.K, part.share_within_reach, marker="o", color=color, label=policy,
            linewidth=1.8, linestyle="--" if policy == "perfect" else "-")
ax.set_xticks(list(FLEET_SIZES))
ax.set_xlabel("Mobile engines staged (K)")
ax.set_ylabel("Share of fire events within reach")
ax.set_ylim(0, 1)
ax.set_title(f"Backtest {pd.Timestamp(days[0]).year}-{pd.Timestamp(days[-1]).year}: {int(total.sum())} fire events, {MAIN_MINUTES} minutes")
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.savefig(FIGURES / f"backtest_{RUN}.png", dpi=160, bbox_inches="tight")
print(f"Wrote outputs/figures/backtest_{RUN}.png")
