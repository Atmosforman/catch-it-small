"""Step 06: flag recorded prescribed burns and define which events are labels.

WHAT THIS SCRIPT DOES
    1. It flags fire events that sit next to a RECORDED prescribed fire or pile
       burn, in place and in time. Those events are planned burns, not wildfires.
    2. It marks which events the model may learn from:
         main label       June to September, not cropland, not a recorded burn
         autumn holdout   October and November, same two filters. These events
                          are NOT used for training. They are kept for one
                          separate sensitivity run.
    3. It measures how much each choice changes the share of events that have
       no official wildfire record.

    There is NO predictive model in this step. It applies fixed rules.

WHY OCTOBER AND NOVEMBER ARE HELD OUT (team decision, 2026-11-13)
    In the study population, about 9 of 10 October-November events have no
    wildfire record. The likely cause is autumn pile burning. The public burn
    record explains under 1 in 10 of them (this script measures that), and
    private burn permits are not public. So the satellite label cannot be
    trusted in autumn. Read docs/Known Limitations - Labels.md.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/06_define_labels.py

INPUTS
    data/raw/calfire/prescribed_fires.geojson     (step 01) burn outlines with dates
    data/processed/ignitions_flagged.parquet      (step 04) events with land-cover flags
    data/interim/events_matched.parquet           (step 05) which events match a wildfire record
    data/interim/fpa_fod_ca_matched.parquet       (step 05) California wildfire records 2012-2020
    data/processed/grid.parquet                   (step 02) each cell's CAL FIRE unit

OUTPUTS
    data/processed/ignition_labels.parquet        all events, plus the columns below
    outputs/tables/labels_by_season.csv           unmatched share by season, before and after the burn flag
    outputs/tables/prescribed_burn_flag_sensitivity.csv   the flag under other distance rules
    outputs/tables/prescribed_burn_flag_by_year.csv       how much the flag explains in each year
    outputs/tables/labels_by_year.csv             label events per year in SRA-majority cells
    outputs/tables/recorded_wildfires_by_season.csv   recorded wildfires and acres by season
    outputs/tables/labels_by_unit.csv             label events per CAL FIRE unit (basis for the pilot region)

COLUMNS ADDED
    season_part         "Jun-Sep", "Oct-Nov" or "Dec-May" (local ignition date)
    rx_burn_flag        True if the event matches a recorded burn (rule below)
    is_main_label       True if Jun-Sep, not cropland_flag, not rx_burn_flag
    is_autumn_holdout   True if Oct-Nov, not cropland_flag, not rx_burn_flag

    Nothing is deleted. Jurisdiction (SRA) is a property of the grid cell, so
    later steps apply it there, not here.

THE BURN RULE
    An event matches a burn record if
      - its ignition point is inside the burn outline or within RX_MAX_DIST_M
        of it (a satellite detection is located to about 375 m), and
      - its ignition date is from RX_DAYS_BEFORE days before the burn's start
        to RX_DAYS_AFTER days after the burn's end.
    Many records have an end date that is wrong by months or years. If the end
    date is missing, is before the start, or is more than RX_MAX_BURN_DAYS after
    the start, the script uses the start date as the end date.
    Records with no start date cannot be used.

    Chance check: the script repeats the match with every event date moved by
    one year. A burn rule that matched by accident would match about as often.

KNOWN LIMITS
    - The publisher states that the burn layer is not complete for all agencies.
      Most of its records are US Forest Service burns on federal land.
    - It holds no private pile burns done under a burn permit.
    - Wildfire records (step 05) end in 2020, so the shares below cover
      2012-2020 only. The flag itself is applied to all years.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RX_FILE = ROOT / "data" / "raw" / "calfire" / "prescribed_fires.geojson"
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
TABLES = ROOT / "outputs" / "tables"

RX_MAX_DIST_M = 1000          # the burn rule: distance from the ignition point to the outline
RX_DAYS_BEFORE = 1            # the burn rule: days before the recorded start
RX_DAYS_AFTER = 2             # the burn rule: days after the recorded end
RX_MAX_BURN_DAYS = 30         # an end date later than this after the start is not believed
SENSITIVITY_DIST_M = (0, 500, 1000, 2000)

MAIN_MONTHS = (6, 7, 8, 9)    # training and evaluation season
HOLDOUT_MONTHS = (10, 11)     # held out of training
VALIDATION_YEARS = (2012, 2020)   # years that have wildfire records (step 05)

# ---------------------------------------------------------------------------
# 1. Read the burn records and build each record's time window
# ---------------------------------------------------------------------------
rx = gpd.read_file(RX_FILE)
print(f"Burn records read: {len(rx):,}")

# Dates are stored as milliseconds since 1970 in UTC. A burn that starts on a
# given day in California is stored as midnight Pacific time, which is 07:00 or
# 08:00 UTC. Convert to Pacific time first, then keep the calendar date.
def local_day(ms):
    stamp = pd.to_datetime(ms, unit="ms", utc=True).dt.tz_convert("America/Los_Angeles")
    return stamp.dt.tz_localize(None).dt.normalize()

rx["start"] = local_day(rx.START_DATE)
rx["end"] = local_day(rx.END_DATE)

has_outline = rx.geometry.notna() & ~rx.geometry.is_empty
has_start = rx.start.notna()
print(f"    without an outline: {(~has_outline).sum():,}   without a start date: {(~has_start).sum():,}")
rx = rx[has_outline & has_start].copy()
print(f"Burn records usable (outline and start date): {len(rx):,}")

# EPSG:3310 is the California projection in meters that the events use.
rx = rx.to_crs(3310)
# Some outlines cross themselves, which breaks distance tests. A buffer of
# zero width rebuilds such an outline without moving it.
broken = ~rx.geometry.is_valid
rx.loc[broken, "geometry"] = rx.loc[broken, "geometry"].buffer(0)
print(f"    outlines repaired: {broken.sum():,}")

end_believed = (rx.end >= rx.start) & (rx.end <= rx.start + pd.Timedelta(days=RX_MAX_BURN_DAYS))
print(f"    end date used as recorded: {end_believed.sum():,}   replaced by the start date: {(~end_believed).sum():,}")
end = rx.end.where(end_believed, rx.start)
rx["window_from"] = rx.start - pd.Timedelta(days=RX_DAYS_BEFORE)
rx["window_to"] = end + pd.Timedelta(days=RX_DAYS_AFTER)

# ---------------------------------------------------------------------------
# 2. Read the events
# ---------------------------------------------------------------------------
events = pd.read_parquet(PROCESSED / "ignitions_flagged.parquet")
matched = pd.read_parquet(INTERIM / "events_matched.parquet")[["event_id", "matched_all_events"]]
n_events = len(events)
events = events.merge(matched, on="event_id", how="left", validate="one_to_one")
assert len(events) == n_events and events.matched_all_events.notna().all(), "step 05 output does not cover every event"
print(f"Fire events read: {n_events:,}")

events["date"] = pd.to_datetime(events.ignition_date)
month = events.date.dt.month
events["season_part"] = np.select([month.isin(MAIN_MONTHS), month.isin(HOLDOUT_MONTHS)], ["Jun-Sep", "Oct-Nov"], "Dec-May")
# "has_record": the event matches an official wildfire record (FPA FOD, step 05).
# Step 05 computed this from all events, so it does not depend on any flag.
events["has_record"] = events.matched_all_events.astype(bool)

points = gpd.GeoDataFrame(events[["event_id", "date"]],
                          geometry=gpd.points_from_xy(events.x_m, events.y_m), crs=3310)

# ---------------------------------------------------------------------------
# 3. Match events to burn records
# ---------------------------------------------------------------------------
def burn_match(max_dist_m):
    """Return two True/False columns for one distance rule.

    real    the event is within max_dist_m of a burn outline and inside that
            burn's time window
    chance  the same test with the event date moved forward by one year
    """
    pairs = gpd.sjoin(points, rx[["window_from", "window_to", "geometry"]],
                      predicate="dwithin", distance=max_dist_m)
    in_window = (pairs.date >= pairs.window_from) & (pairs.date <= pairs.window_to)
    moved = pairs.date + pd.Timedelta(days=365)
    in_window_moved = (moved >= pairs.window_from) & (moved <= pairs.window_to)
    return (events.event_id.isin(pairs.event_id[in_window]),
            events.event_id.isin(pairs.event_id[in_window_moved]))

results = {d: burn_match(d) for d in SENSITIVITY_DIST_M}
events["rx_burn_flag"], events["rx_chance"] = results[RX_MAX_DIST_M]

not_planned = ~events.cropland_flag & ~events.rx_burn_flag
events["is_main_label"] = (events.season_part == "Jun-Sep") & not_planned
events["is_autumn_holdout"] = (events.season_part == "Oct-Nov") & not_planned

print(f"\nEvents flagged as recorded burns (all years, all land): {events.rx_burn_flag.sum():,} of {n_events:,}")
print(f"    also cropland-flagged: {(events.rx_burn_flag & events.cropland_flag).sum():,}")
print(f"Main label events (Jun-Sep): {events.is_main_label.sum():,}")
print(f"Autumn holdout events (Oct-Nov): {events.is_autumn_holdout.sum():,}")

# ---------------------------------------------------------------------------
# 4. Save the events
# ---------------------------------------------------------------------------
keep = [c for c in events.columns if c not in ("date", "matched_all_events", "has_record", "rx_chance")]
events[keep].to_parquet(PROCESSED / "ignition_labels.parquet", index=False)
print(f"Wrote data/processed/ignition_labels.parquet: {n_events:,} rows (no events removed)")

# ---------------------------------------------------------------------------
# 5. Tables: what the season choice and the burn flag do to label quality
# ---------------------------------------------------------------------------
# The study population is where the model is trained and tested: cells where
# State Responsibility Area is more than half the cell. Cropland-flagged events
# are already out (step 04). Only 2012-2020 has wildfire records to compare with.
checkable = events[events.year.between(*VALIDATION_YEARS) & ~events.cropland_flag]
study = checkable[checkable.sra_frac > 0.5]


def season_table(e, population):
    """One row per season part: events, share with no wildfire record, effect of the burn flag."""
    rows = []
    for part in ("Jun-Sep", "Oct-Nov", "Dec-May"):
        p = e[e.season_part == part]
        no_record = p[~p.has_record]
        left = p[~p.rx_burn_flag]
        rows.append({
            "population": population, "season_part": part,
            "events": len(p),
            "events_no_wildfire_record": len(no_record),
            "no_record_share": 1 - p.has_record.mean(),
            "burn_flagged": int(p.rx_burn_flag.sum()),
            "burn_flagged_with_no_record": int(no_record.rx_burn_flag.sum()),
            "burn_flagged_that_have_a_record": int((p.rx_burn_flag & p.has_record).sum()),
            "share_of_no_record_events_explained": no_record.rx_burn_flag.mean(),
            "explained_by_chance": no_record.rx_chance.mean(),
            "events_after_flag": len(left),
            "no_record_share_after_flag": 1 - left.has_record.mean(),
        })
    return pd.DataFrame(rows)


TABLES.mkdir(parents=True, exist_ok=True)
by_season = pd.concat([season_table(study, "study population (SRA-majority cells, not cropland)"),
                       season_table(checkable, "all California (not cropland)")])
by_season.to_csv(TABLES / "labels_by_season.csv", index=False)
percent = "{:.1%}".format
share_cols = ["no_record_share", "share_of_no_record_events_explained", "explained_by_chance", "no_record_share_after_flag"]
print(f"\nLabel quality by season, {VALIDATION_YEARS[0]}-{VALIDATION_YEARS[1]} (wrote outputs/tables/labels_by_season.csv):")
print(by_season.to_string(index=False, formatters={c: percent for c in share_cols}))

# The same flag under other distance rules, for the events the flag is meant for:
# study population events that have no wildfire record.
rows = []
for d, (real, chance) in results.items():
    for part in ("Jun-Sep", "Oct-Nov"):
        p = study[study.season_part == part]
        no_record, with_record = p[~p.has_record], p[p.has_record]
        rows.append({"max_distance_m": d, "season_part": part,
                     "no_record_events": len(no_record),
                     "explained_share": real[no_record.index].mean(),
                     "explained_by_chance": chance[no_record.index].mean(),
                     "events_with_a_record": len(with_record),
                     "wrongly_flagged_share": real[with_record.index].mean(),
                     "rule_used": d == RX_MAX_DIST_M})
sensitivity = pd.DataFrame(rows)
sensitivity.to_csv(TABLES / "prescribed_burn_flag_sensitivity.csv", index=False)
print("\nThe burn flag under other distance rules, study population (wrote outputs/tables/prescribed_burn_flag_sensitivity.csv):")
print(sensitivity.to_string(index=False, formatters={c: percent for c in ("explained_share", "explained_by_chance", "wrongly_flagged_share")}))

# Coverage by year. Uneven coverage shows that the burn layer is not complete.
autumn = study[(study.season_part == "Oct-Nov") & ~study.has_record]
by_year = autumn.groupby("year").agg(oct_nov_events_no_record=("event_id", "size"),
                                     burn_flagged=("rx_burn_flag", "sum"),
                                     explained_share=("rx_burn_flag", "mean"))
usable_per_year = rx[rx.start.dt.month.isin(HOLDOUT_MONTHS)].groupby(rx.start.dt.year).size()
by_year["usable_oct_nov_burn_records_statewide"] = usable_per_year.reindex(by_year.index).fillna(0).astype(int)
by_year.to_csv(TABLES / "prescribed_burn_flag_by_year.csv")
print("\nStudy population, Oct-Nov events with no wildfire record, by year (wrote outputs/tables/prescribed_burn_flag_by_year.csv):")
print(by_year.to_string(formatters={"explained_share": percent}))

# ---------------------------------------------------------------------------
# 6. Tables: label counts per year, and what the autumn holdout leaves out
# ---------------------------------------------------------------------------
# Label events per year in SRA-majority cells. These are the positive examples
# the model learns from (main) and the ones held out (autumn).
in_study_cells = events[events.sra_frac > 0.5]
per_year = in_study_cells.groupby("year").agg(main_label_events=("is_main_label", "sum"),
                                              autumn_holdout_events=("is_autumn_holdout", "sum"))
per_year.to_csv(TABLES / "labels_by_year.csv")
print(f"\nLabel events per year in SRA-majority cells (wrote outputs/tables/labels_by_year.csv). "
      f"Totals: main {per_year.main_label_events.sum():,}, autumn holdout {per_year.autumn_holdout_events.sum():,}")
print(per_year.T.to_string())

# How much RECORDED wildfire activity falls in each season part. This shows
# what a June-September model does not cover. Source: the wildfire records
# that step 05 prepared (FPA FOD, California, 2012-2020).
fires = pd.read_parquet(INTERIM / "fpa_fod_ca_matched.parquet")
fires = fires[fires.sra_frac > 0.5]
fire_month = pd.to_datetime(fires.discovery).dt.month
fires = fires.assign(season_part=np.select([fire_month.isin(MAIN_MONTHS), fire_month.isin(HOLDOUT_MONTHS)],
                                           ["Jun-Sep", "Oct-Nov"], "Dec-May"))
recorded = fires.groupby("season_part").agg(recorded_wildfires=("FOD_ID", "size"),
                                            fires_10_acres_or_more=("FIRE_SIZE", lambda s: int((s >= 10).sum())),
                                            fires_300_acres_or_more=("FIRE_SIZE", lambda s: int((s >= 300).sum())),
                                            acres_burned=("FIRE_SIZE", "sum"))
recorded["share_of_fires"] = recorded.recorded_wildfires / recorded.recorded_wildfires.sum()
recorded["share_of_acres"] = recorded.acres_burned / recorded.acres_burned.sum()
recorded = recorded.loc[["Jun-Sep", "Oct-Nov", "Dec-May"]]
recorded.to_csv(TABLES / "recorded_wildfires_by_season.csv")
print(f"\nRecorded wildfires in SRA-majority cells, {VALIDATION_YEARS[0]}-{VALIDATION_YEARS[1]}: {len(fires):,} "
      "(wrote outputs/tables/recorded_wildfires_by_season.csv)")
print(recorded.to_string(formatters={"share_of_fires": percent, "share_of_acres": percent, "acres_burned": "{:,.0f}".format}))

# ---------------------------------------------------------------------------
# 7. Table: label events per CAL FIRE unit (the basis for the pilot region)
# ---------------------------------------------------------------------------
# The project builds its pilot in one region before it runs statewide. This
# table compares the units as candidates. All counts are for SRA-majority
# cells. "Main label events" are June-September events (section 3).
grid = pd.read_parquet(PROCESSED / "grid.parquet")[["cell_id", "unit_code", "unit_name", "sra_frac", "pilot_region"]]
study_cells = grid[grid.sra_frac > 0.5]
unit_of_cell = grid.set_index("cell_id").unit_code
main = in_study_cells[in_study_cells.is_main_label].assign(unit_code=lambda d: d.cell_id.map(unit_of_cell))
summer_fires = fires[fires.season_part == "Jun-Sep"].assign(unit_code=lambda d: d.cell_id.map(unit_of_cell))
checked = main[main.year.between(*VALIDATION_YEARS)]

by_unit = pd.DataFrame({
    "unit_name": study_cells.groupby("unit_code").unit_name.first(),
    "pilot_region": study_cells.groupby("unit_code").pilot_region.first(),
    "sra_majority_cells": study_cells.groupby("unit_code").size(),
    "main_label_events": main.groupby("unit_code").size(),
    "in_training_years_2012_2023": main[main.year <= 2023].groupby("unit_code").size(),
    "in_test_years_2024_2025": main[main.year >= 2024].groupby("unit_code").size(),
    "with_2_or_more_detections": main[main.n_detections >= 2].groupby("unit_code").size(),
    "no_wildfire_record_share_2012_2020": 1 - checked.groupby("unit_code").has_record.mean(),
    "recorded_wildfires_jun_sep_2012_2020": summer_fires.groupby("unit_code").size(),
})
count_cols = [c for c in by_unit.columns if c not in ("unit_name", "pilot_region", "no_wildfire_record_share_2012_2020")]
by_unit[count_cols] = by_unit[count_cols].fillna(0).astype(int)
by_unit["events_per_1000_cells_per_year"] = (by_unit.main_label_events / by_unit.sra_majority_cells
                                             / events.year.nunique() * 1000).round(1)
by_unit = by_unit.sort_values("main_label_events", ascending=False)
assert by_unit.main_label_events.sum() == len(main), "some label events have no unit"
by_unit.to_csv(TABLES / "labels_by_unit.csv")
print("\nMain label events per CAL FIRE unit, SRA-majority cells (wrote outputs/tables/labels_by_unit.csv):")
print(by_unit.to_string(formatters={"no_wildfire_record_share_2012_2020": percent}))
p = by_unit[by_unit.pilot_region]
print(f"\nPilot region ({', '.join(p.index)}): {p.sra_majority_cells.sum():,} cells, {p.main_label_events.sum():,} main label events "
      f"({p.in_training_years_2012_2023.sum():,} in training years, {p.in_test_years_2024_2025.sum():,} in test years), "
      f"{p.with_2_or_more_detections.sum():,} with 2 or more detections")
pilot_checked = checked[checked.unit_code.isin(p.index)]
print(f"Pilot region events with no wildfire record, {VALIDATION_YEARS[0]}-{VALIDATION_YEARS[1]}: "
      f"{1 - pilot_checked.has_record.mean():.1%} of {len(pilot_checked):,} "
      f"(all SRA-majority cells: {1 - checked.has_record.mean():.1%} of {len(checked):,})")
