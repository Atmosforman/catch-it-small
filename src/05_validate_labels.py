"""Step 05: check the satellite fire events against official fire records.

WHAT THIS SCRIPT DOES
    Step 03 built fire events from satellite detections. Step 04 flagged the
    events that start on cropland. This script measures how good the events
    are as labels, before and after the cropland-flagged events are removed. It compares them with the USFS fire occurrence
    database (FPA FOD), which lists wildfires reported by federal, state and
    local agencies through 2020.

    There is NO predictive model in this step. It matches records by distance
    and date, then counts.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/05_validate_labels.py

INPUTS
    data/raw/fpa_fod/RDS-2013-0009.6_Data_Format4_SQLITE.zip   (step 01)
    data/interim/firms_ca_detections.parquet                   (step 03)
    data/processed/ignitions_flagged.parquet                   (step 04)
    data/processed/grid.parquet                                (step 02)

OUTPUTS (all in outputs/tables/)
    validation_detection_by_size.csv   share of recorded fires the satellite saw
    validation_lag.csv                 days between discovery and first detection
    validation_unmatched_events.csv    share of satellite events with no record
    validation_fragmentation.csv       how often one fire becomes several events
    validation_cropland_effect.csv     the main numbers with and without the cropland flag
    data/interim/fpa_fod_ca_matched.parquet   one row per recorded fire, with its match result
    data/interim/events_matched.parquet       one row per event, with its match result

WHICH EVENTS COUNT AS LABELS
    Questions 1 to 4 use the LABEL events: all events except those that step 04
    flagged as cropland. Question 5 then shows what the flag changed.

THE FIVE QUESTIONS
    1. Detection rate. Of the recorded fires, what share did the satellite see,
       by final fire size? (Expected: low for small fires, high for large.)
    2. Timing. When the satellite did see a fire, how many days after the
       recorded discovery was the first detection?
    3. Unmatched events. What share of satellite events has no recorded fire
       nearby at that time?
    4. Fragmentation. How often does one recorded fire appear as several
       satellite events? Each extra event would be a false "new ignition".
    5. Effect of the cropland flag. How do the numbers above change when the
       flagged events are removed? And how many flagged events DID match a
       recorded wildfire (real fires that the flag would remove by mistake)?

HOW A MATCH IS DEFINED
    A recorded fire and a satellite event (or detection) match when both hold:
      - Distance: the satellite point is within SEARCH_BASE_M of the fire's
        recorded origin, plus the fire's own radius. The radius is that of a
        circle with the fire's final area. Large fires are seen far from their
        origin, and recorded origins can be off by a kilometer or more.
      - Time: the satellite date is from 1 day before the discovery date to
        2 days after the containment date (or after discovery, if no
        containment date is recorded).

HOW TO READ THE RESULTS (limits of this check)
    - "Unmatched" does not mean "false". The database holds wildfires only.
      A prescribed burn, a field burn, or a wildfire that no agency reported
      to this database all show up as unmatched.
    - Matches can happen by chance in busy areas. The script measures that
      rate by repeating the test with every fire moved one year earlier.
    - The database ends in 2020, so 2021-2025 events cannot be checked.
"""
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RAW_ZIP = ROOT / "data" / "raw" / "fpa_fod" / "RDS-2013-0009.6_Data_Format4_SQLITE.zip"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "outputs" / "tables"

SEARCH_BASE_M = 2000          # base search distance around a recorded origin
DAYS_BEFORE = 1               # a satellite date may be this many days before discovery
DAYS_AFTER = 2                # ... and this many days after containment
CHANCE_SHIFT_DAYS = 365       # the by-chance test moves each fire this many days earlier
SQ_M_PER_ACRE = 4046.86
SNPP_START = pd.Timestamp("2012-01-20")    # first day of S-NPP data
RECORDS_END = pd.Timestamp("2020-12-31")   # last day covered by the fire database
DAY_ZERO = pd.Timestamp("2012-01-01")      # step 03 counts days from this date
SEASON_MONTHS = range(6, 12)               # June through November
SIZE_CLASS_ACRES = {"A": "under 0.25", "B": "0.25 to 10", "C": "10 to 100", "D": "100 to 300",
                    "E": "300 to 1,000", "F": "1,000 to 5,000", "G": "5,000 or more"}

pd.set_option("display.width", 220)
TABLES.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Read the recorded fires for California, 2012-2020
# ---------------------------------------------------------------------------
# The raw download is a zip that holds one SQLite database file. The raw zip
# is never changed. We unpack a working copy into data/interim/ once.
with zipfile.ZipFile(RAW_ZIP) as z:
    member = [m for m in z.infolist() if m.filename.lower().endswith(".sqlite")][0]
    db_path = INTERIM / "fpa_fod" / Path(member.filename).name
    if not db_path.exists() or db_path.stat().st_size != member.file_size:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with z.open(member) as src, db_path.open("wb") as dst:
            while chunk := src.read(1 << 22):
                dst.write(chunk)

con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)   # mode=ro: open read-only
us_rows = con.execute("select count(*) from Fires").fetchone()[0]
fires = pd.read_sql(
    """select FOD_ID, FIRE_NAME, FIRE_YEAR, DISCOVERY_DOY, CONT_DOY, LATITUDE, LONGITUDE,
              FIRE_SIZE, FIRE_SIZE_CLASS, NWCG_CAUSE_CLASSIFICATION, NWCG_GENERAL_CAUSE
       from Fires where STATE = 'CA' and FIRE_YEAR between 2012 and 2020""", con)
con.close()
print(f"Recorded fires: {us_rows:,} in the US database -> {len(fires):,} in California, 2012-2020")

# Dates. The database stores the day of the year (1 = January 1).
fires["discovery"] = pd.to_datetime(fires.FIRE_YEAR.astype(str) + "-01-01") + pd.to_timedelta(fires.DISCOVERY_DOY - 1, unit="D")
contained = pd.to_datetime(fires.FIRE_YEAR.astype(str) + "-01-01") + pd.to_timedelta(fires.CONT_DOY - 1, unit="D")
# A containment day earlier than the discovery day means it fell in the next year.
contained = contained.where(~(contained < fires.discovery), contained + pd.DateOffset(years=1))
fires["has_containment_date"] = fires.CONT_DOY.notna()
# No containment date recorded: use the discovery date. This is the usual case
# for small fires that were out the same day.
fires["contained"] = contained.fillna(fires.discovery)
print(f"Fires with no containment date (discovery date used): {(~fires.has_containment_date).sum():,}")

# The satellite record starts on 2012-01-20. Earlier fires cannot be checked.
n = len(fires)
fires = fires[fires.discovery >= SNPP_START].reset_index(drop=True)
print(f"Keep fires discovered on or after {SNPP_START.date()}: in {n:,}, out {len(fires):,}")

# Position in meters, and the grid cell of each fire's origin.
grid = pd.read_parquet(PROCESSED / "grid.parquet")
to_meters = Transformer.from_crs(4326, 3310, always_xy=True)
fires["x_m"], fires["y_m"] = to_meters.transform(fires.LONGITUDE.values, fires.LATITUDE.values)
RES, N_COLS = 1 / 24, 1386            # same grid formula as step 03
lat_of_row0 = (grid.lat + grid.iy * RES).median()
lon_of_col0 = (grid.lon - grid.ix * RES).median()
fires["cell_id"] = (np.rint((lat_of_row0 - fires.LATITUDE) / RES).astype(int) * N_COLS
                    + np.rint((fires.LONGITUDE - lon_of_col0) / RES).astype(int))
fires = fires.merge(grid[["cell_id", "sra_frac", "main_jurisdiction"]], on="cell_id", how="left")
print(f"Fires whose origin is outside every California grid cell (kept, no jurisdiction): {fires.sra_frac.isna().sum():,}")

# The "study population": what the forecasting model will be trained on.
fires["in_season"] = fires.discovery.dt.month.isin(SEASON_MONTHS)
fires["study_population"] = fires.in_season & (fires.sra_frac > 0.5)

# Search distance and time window for each fire (see "How a match is defined").
fires["radius_m"] = np.sqrt(fires.FIRE_SIZE * SQ_M_PER_ACRE / np.pi)
fires["search_m"] = SEARCH_BASE_M + fires.radius_m
fires["win_start"] = (fires.discovery - DAY_ZERO).dt.days - DAYS_BEFORE
fires["win_end"] = (fires.contained - DAY_ZERO).dt.days + DAYS_AFTER
fires["discovery_day"] = (fires.discovery - DAY_ZERO).dt.days

# ---------------------------------------------------------------------------
# 2. Read the satellite side: kept detections and fire events
# ---------------------------------------------------------------------------
det = pd.read_parquet(INTERIM / "firms_ca_detections.parquet", columns=["x_m", "y_m", "day_num", "status"])
det = det[det.status == "kept"]
events = pd.read_parquet(PROCESSED / "ignitions_flagged.parquet")
events["day_num"] = (events.ignition_date - DAY_ZERO).dt.days
events["is_label"] = ~events.cropland_flag      # label events: not flagged as cropland
print(f"Satellite side: {len(det):,} kept detections, {len(events):,} fire events (2012-2025), "
      f"of which {events.is_label.sum():,} are label events and {events.cropland_flag.sum():,} are cropland-flagged")

# A k-d tree is an index that answers "which points are within X meters of
# here?" quickly, without comparing every pair.
det_tree = cKDTree(det[["x_m", "y_m"]].values)
det_day = det.day_num.values

# ---------------------------------------------------------------------------
# 3. Match every recorded fire against the satellite data
# ---------------------------------------------------------------------------
origins = fires[["x_m", "y_m"]].values
win_start, win_end, disc_day = fires.win_start.values, fires.win_end.values, fires.discovery_day.values
n_fires = len(fires)

# 3a. Detections. Is any kept detection near each fire, inside its time window?
#     This does not depend on how detections were grouped into events.
near_det = det_tree.query_ball_point(origins, r=fires.search_m.values)
seen_any = np.zeros(n_fires, dtype=bool)        # any detection in distance and time
seen_by_chance = np.zeros(n_fires, dtype=bool)  # the same test, one year earlier
for i in range(n_fires):
    if near_det[i]:
        days = det_day[near_det[i]]
        seen_any[i] = ((days >= win_start[i]) & (days <= win_end[i])).any()
        seen_by_chance[i] = ((days >= win_start[i] - CHANCE_SHIFT_DAYS)
                             & (days <= win_end[i] - CHANCE_SHIFT_DAYS)).any()
fires["seen_any_detection"] = seen_any
fires["seen_by_chance_test"] = seen_by_chance


def match_events(ev):
    """Match the recorded fires against one set of events.

    ev is a table of events (all of them, or only the label events).
    Returns two tables:
      per_fire   one row per recorded fire: how many events start near it in
                 its time window, how many days the earliest one lags the
                 discovery, and whether one starts within 1 day of discovery
      per_event  one row per event in ev: whether it lies in some fire's
                 window, and whether it is the earliest event for some fire
    """
    tree = cKDTree(ev[["x_m", "y_m"]].values)
    ev_day = ev.day_num.values
    near = tree.query_ball_point(origins, r=fires.search_m.values)
    n_matched = np.zeros(n_fires, dtype=int)
    lag = np.full(n_fires, np.nan)
    on_time = np.zeros(n_fires, dtype=bool)
    ev_matched = np.zeros(len(ev), dtype=bool)
    ev_first = np.zeros(len(ev), dtype=bool)
    for i in range(n_fires):
        if not near[i]:
            continue
        idx = np.asarray(near[i])
        days = ev_day[idx]
        ok = (days >= win_start[i]) & (days <= win_end[i])
        if ok.any():
            idx, days = idx[ok], days[ok]
            n_matched[i] = len(idx)
            lag[i] = days.min() - disc_day[i]
            on_time[i] = (np.abs(days - disc_day[i]) <= 1).any()
            ev_matched[idx] = True
            ev_first[idx[np.argmin(days)]] = True
    per_fire = pd.DataFrame({"n_events_matched": n_matched, "has_event": n_matched > 0,
                             "event_within_1_day": on_time, "lag_days": lag}, index=fires.index)
    per_event = pd.DataFrame({"event_id": ev.event_id.values, "matched_to_record": ev_matched,
                              "first_event_of_a_fire": ev_first})
    return per_fire, per_event


# Run the match twice: on every event, and on the label events only.
fire_all, event_all = match_events(events)
fire_lab, event_lab = match_events(events[events.is_label])

# Questions 1 to 4 below use the label events.
fires = fires.join(fire_lab)
events = events.merge(event_lab, on="event_id", how="left")
events[["matched_to_record", "first_event_of_a_fire"]] = events[["matched_to_record", "first_event_of_a_fire"]].fillna(False).astype(bool)
# Keep the all-event result too, for question 5.
events = events.merge(event_all.rename(columns={"matched_to_record": "matched_all_events",
                                                "first_event_of_a_fire": "first_all_events"}), on="event_id")

# ---------------------------------------------------------------------------
# 4. Question 1: detection rate by fire size
# ---------------------------------------------------------------------------
def detection_table(f, label):
    """Share of recorded fires seen by the satellite, per size class."""
    t = f.groupby("FIRE_SIZE_CLASS").agg(
        fires=("FOD_ID", "size"),
        seen_any_detection=("seen_any_detection", "mean"),
        by_chance_rate=("seen_by_chance_test", "mean"),
        has_event_start=("has_event", "mean"),
        event_within_1_day=("event_within_1_day", "mean"),
    )
    total = pd.DataFrame({"fires": [len(f)], "seen_any_detection": [f.seen_any_detection.mean()],
                          "by_chance_rate": [f.seen_by_chance_test.mean()],
                          "has_event_start": [f.has_event.mean()],
                          "event_within_1_day": [f.event_within_1_day.mean()]}, index=["all"])
    t = pd.concat([t, total])
    t.insert(0, "acres", [SIZE_CLASS_ACRES.get(k, "") for k in t.index])
    t.insert(0, "population", label)
    return t


detection = pd.concat([detection_table(fires, "all California"),
                       detection_table(fires[fires.study_population], "June-Nov, SRA-majority cells")])
detection.index.name = "size_class"
detection.to_csv(TABLES / "validation_detection_by_size.csv")
print("\nQUESTION 1. Share of recorded fires the satellite saw, by final size class")
print("  seen_any_detection = a kept detection near the fire while it burned")
print("  by_chance_rate     = the same test one year earlier (how often a match is luck)")
print("  has_event_start    = a fire event STARTS near the fire while it burned (a usable label)")
print("  event_within_1_day = that start is within 1 day of the recorded discovery")
print(detection.to_string(float_format=lambda v: f"{v:.1%}"))

# ---------------------------------------------------------------------------
# 5. Question 2: timing of the first detection
# ---------------------------------------------------------------------------
with_event = fires[fires.has_event]
lag_group = pd.cut(with_event.lag_days, [-10, -1, 0, 1, 2, 5, 10**4],
                   labels=["1 day before", "same day", "1 day after", "2 days after", "3-5 days after", "6+ days after"])
lag = pd.crosstab(lag_group, with_event.FIRE_SIZE_CLASS.isin(list("ABC")).map({True: "under 100 acres", False: "100+ acres"}))
lag["all"] = lag.sum(axis=1)
lag_share = (lag / lag.sum()).round(4)
lag_share.insert(0, "fires", lag["all"])
lag_share.index.name = "first_event_vs_discovery"
lag_share.to_csv(TABLES / "validation_lag.csv")
print(f"\nQUESTION 2. First event start compared with the recorded discovery date ({len(with_event):,} fires with an event)")
print(lag_share.to_string(float_format=lambda v: f"{v:.1%}"))

# ---------------------------------------------------------------------------
# 6. Question 3: satellite events with no recorded fire
# ---------------------------------------------------------------------------
# Only events up to the end of 2020 can be checked.
checkable = events[events.ignition_date <= RECORDS_END].copy()   # label and flagged events
ev = checkable[checkable.is_label].copy()                        # label events only
ev["size_group"] = pd.cut(ev.n_detections, [0, 1, 2, 4, 9, 49, 10**9],
                          labels=["1 detection", "2", "3-4", "5-9", "10-49", "50+"]).astype(str)
ev["season"] = ev.in_season.map({True: "June-Nov", False: "Dec-May"})
ev["month"] = ev.ignition_date.dt.month
ev["study_population"] = ev.in_season & (ev.sra_frac > 0.5)
checkable["study_population"] = checkable.in_season & (checkable.sra_frac > 0.5)


def unmatched_table(e, by, label):
    """Events and the share with no recorded fire, grouped by one column."""
    t = e.groupby(by, observed=True).agg(events=("event_id", "size"),
                                         unmatched_share=("matched_to_record", lambda s: 1 - s.mean()))
    t.index = t.index.astype(str)
    t.index.name = "group"
    t.insert(0, "grouped_by", label)
    return t


unmatched = pd.concat([
    unmatched_table(ev.assign(all="all events"), "all", "all events 2012-2020"),
    unmatched_table(ev, "season", "season"),
    unmatched_table(ev, "main_jurisdiction", "jurisdiction of the cell"),
    unmatched_table(ev, "size_group", "event size"),
    unmatched_table(ev, "month", "month"),
    unmatched_table(ev[ev.study_population].assign(all="all"), "all", "STUDY POPULATION (June-Nov, SRA-majority)"),
    unmatched_table(ev[ev.study_population], "size_group", "study population, by event size"),
])
unmatched.to_csv(TABLES / "validation_unmatched_events.csv")
print(f"\nQUESTION 3. Label events 2012-2020 with no recorded wildfire nearby ({len(ev):,} events, cropland-flagged removed)")
print("  Unmatched is not the same as false. See the header of this script.")
print(unmatched.to_string(float_format=lambda v: f"{v:.1%}"))

# ---------------------------------------------------------------------------
# 7. Question 4: one fire, several events
# ---------------------------------------------------------------------------
frag = with_event.groupby("FIRE_SIZE_CLASS").n_events_matched.agg(
    fires_with_event="size", mean_events="mean", median_events="median",
    share_with_2plus=lambda s: (s >= 2).mean(), max_events="max")
frag.insert(0, "acres", [SIZE_CLASS_ACRES[k] for k in frag.index])
frag.to_csv(TABLES / "validation_fragmentation.csv")
matched_ev = ev[ev.matched_to_record]
extra = matched_ev[~matched_ev.first_event_of_a_fire]
print("\nQUESTION 4. How many satellite events start inside one recorded fire's place and time")
print(frag.to_string(float_format=lambda v: f"{v:.2f}"))
print(f"\nOf {len(matched_ev):,} matched events, {len(extra):,} ({len(extra) / len(matched_ev):.1%}) are not the "
      f"first event of any recorded fire.")
print("These are later or secondary events of a fire that was already burning.")
study_matched = matched_ev[matched_ev.study_population]
study_extra = study_matched[~study_matched.first_event_of_a_fire]
print(f"In the study population: {len(study_extra):,} of {len(study_matched):,} matched events "
      f"({len(study_extra) / max(len(study_matched), 1):.1%}).")

# ---------------------------------------------------------------------------
# 8. Question 5: effect of the cropland flag
# ---------------------------------------------------------------------------
def effect_row(label, e, matched_col):
    """One line of the before / after table for a set of events."""
    return {"events_used": label, "events": len(e), "unmatched_share": 1 - e[matched_col].mean(),
            "study_events": int(e.study_population.sum()),
            "study_unmatched_share": 1 - e.loc[e.study_population, matched_col].mean()}


effect = pd.DataFrame([
    effect_row("all events (before the flag)", checkable, "matched_all_events"),
    effect_row("label events (cropland-flagged removed)", checkable[checkable.is_label], "matched_to_record"),
    effect_row("the cropland-flagged events alone", checkable[~checkable.is_label], "matched_all_events"),
]).set_index("events_used")
effect["fires_with_event_start"] = [fire_all.has_event.mean(), fire_lab.has_event.mean(), np.nan]
effect.to_csv(TABLES / "validation_cropland_effect.csv")
flagged = checkable[~checkable.is_label]
print("\nQUESTION 5. Effect of the cropland flag (events 2012-2020)")
print("  study_* columns = June to November, SRA-majority cells")
print("  fires_with_event_start = share of ALL recorded fires that get an event start")
print(effect.to_string(float_format=lambda v: f"{v:.1%}"))
print(f"\nCost of the flag: {int(flagged.matched_all_events.sum()):,} of {len(flagged):,} flagged events "
      f"({flagged.matched_all_events.mean():.1%}) DID match a recorded wildfire.")
print(f"In the study population: {int(flagged[flagged.study_population].matched_all_events.sum()):,} of "
      f"{int(flagged.study_population.sum()):,} flagged events matched a recorded wildfire.")

# ---------------------------------------------------------------------------
# 9. Save the row-level results for later steps
# ---------------------------------------------------------------------------
fires.to_parquet(INTERIM / "fpa_fod_ca_matched.parquet", index=False)
events[["event_id", "is_label", "matched_to_record", "first_event_of_a_fire", "matched_all_events"]].to_parquet(INTERIM / "events_matched.parquet", index=False)
print(f"\nWrote data/interim/fpa_fod_ca_matched.parquet: {len(fires):,} rows")
print(f"Wrote data/interim/events_matched.parquet: {len(events):,} rows")
