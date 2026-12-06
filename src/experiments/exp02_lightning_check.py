"""Experiment 02: is the public lightning record useful for this project?

THIS IS AN EXPERIMENT, NOT A PIPELINE STEP
    It supports one team decision: whether to add lightning (option 1C in
    docs/Decision - Forecast Signal Options.md). It changes no pipeline file.

THE DATA
    NOAA's Severe Weather Data Inventory (SWDI) publishes daily counts of
    cloud-to-ground lightning flashes for each 0.1-degree tile (about 11 km by
    9 km), from the Vaisala National Lightning Detection Network (NLDN). The
    single strikes are restricted to NOAA staff. The tile counts are public:
        https://www.ncei.noaa.gov/swdiws/csv/nldn/<start>:<end>?stat=tilesum:<lon>,<lat>
    One request returns one tile for a date range of up to one year.

THE QUESTION
    Do the tile counts line up with lightning fires? If they do, fires that the
    record calls "Natural" (lightning) should have lightning in their tile in the
    days before discovery far more often than fires with a human cause. Fires
    can smolder for days after a strike before anyone finds them, so the window
    is WINDOW_DAYS days before discovery up to the discovery day.

WHAT IT DOES
    1. Takes every natural-cause recorded wildfire in the pilot study cells,
       June to September 2012 to 2020, and the same number of human-cause fires
       drawn at random (fixed seed).
    2. Asks the service for the lightning counts in each fire's tile over its
       window. Answers are saved, so a rerun downloads nothing twice.
    3. Compares the two groups.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/experiments/exp02_lightning_check.py

    About 30 minutes on the first run (one request at a time, a pause between).

INPUTS
    data/interim/fpa_fod_ca_matched.parquet     (step 05) recorded wildfires with their cell
    data/processed/grid.parquet                 (step 02) pilot study cells

OUTPUTS
    data/raw/lightning_check/<lon>_<lat>_<start>_<end>.csv   saved service answers (not in git)
    outputs/tables/experiment_lightning_check_pilot.csv      one row per fire
    outputs/tables/experiment_lightning_summary_pilot.csv    the comparison

LIMITS
    - Only the fire's own tile is checked, not the tiles around it. A strike a
      few kilometers away in the next tile is missed.
    - The record's cause field is missing for about 31% of fires. Those are
      left out.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
CACHE = ROOT / "data" / "raw" / "lightning_check"
TABLES = ROOT / "outputs" / "tables"
SERVICE = "https://www.ncei.noaa.gov/swdiws/csv/nldn"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download script)"}   # generic, no personal details
WINDOW_DAYS = 7          # days before discovery that are checked, plus the discovery day
PAUSE_SECONDS = 0.5      # pause between requests, to be polite to the service
SEED = 15774

# ---------------------------------------------------------------------------
# 1. The fires to check
# ---------------------------------------------------------------------------
grid = pd.read_parquet(ROOT / "data" / "processed" / "grid.parquet")
pilot_cells = grid[grid.pilot_region & (grid.sra_frac > 0.5)].cell_id
fires = pd.read_parquet(ROOT / "data" / "interim" / "fpa_fod_ca_matched.parquet")
fires["date"] = pd.to_datetime(fires.discovery).dt.normalize()
fires = fires[fires.cell_id.isin(pilot_cells) & fires.date.dt.month.isin([6, 7, 8, 9])]
natural = fires[fires.NWCG_CAUSE_CLASSIFICATION == "Natural"]
human = fires[fires.NWCG_CAUSE_CLASSIFICATION == "Human"].sample(len(natural), random_state=SEED)
check = pd.concat([natural.assign(group="natural (lightning)"), human.assign(group="human")], ignore_index=True)
print(f"Fires to check: {len(natural)} natural-cause and {len(human)} human-cause (random sample of "
      f"{(fires.NWCG_CAUSE_CLASSIFICATION == 'Human').sum():,})")


# ---------------------------------------------------------------------------
# 2. Ask the service, one fire at a time
# ---------------------------------------------------------------------------
def lightning(lon, lat, first_day, last_day):
    """Daily flash counts in one tile from first_day to last_day (both included).

    Returns a dictionary {date: flashes}. Days without lightning are absent.
    A failed request raises an error: the script stops rather than guess.
    """
    lon, lat = round(lon, 1), round(lat, 1)
    start, end = first_day.strftime("%Y%m%d"), (last_day + pd.Timedelta(days=1)).strftime("%Y%m%d")  # end is exclusive
    path = CACHE / f"{lon}_{lat}_{start}_{end}.csv"
    if not path.exists():
        for attempt in range(1, 6):
            r = requests.get(f"{SERVICE}/{start}:{end}", params={"stat": f"tilesum:{lon},{lat}"},
                             headers=HEADERS, timeout=120)
            # A tile with lightning starts with a "DAY,..." header. A tile with
            # none returns only the summary block ("summary / count,0").
            if r.status_code == 200 and (r.text.startswith("DAY,") or r.text.startswith("summary")):
                break
            time.sleep(5 * attempt)
        else:
            raise SystemExit(f"ERROR: the service failed for tile {lon},{lat} {start}:{end} "
                             f"(HTTP {r.status_code}): {r.text[:200]}")
        path.write_text(r.text)
        time.sleep(PAUSE_SECONDS)
    out = {}
    for line in path.read_text().splitlines():
        if line[:2] == "20":                       # data lines start with the year
            day, _, _, count = line.split(",")
            out[pd.Timestamp(day)] = int(count)
    return out


CACHE.mkdir(parents=True, exist_ok=True)
rows = []
for n, fire in enumerate(check.itertuples(), start=1):
    first = fire.date - pd.Timedelta(days=WINDOW_DAYS)
    counts = lightning(fire.LONGITUDE, fire.LATITUDE, first, fire.date)
    flash_days = sorted(counts)
    rows.append({"FOD_ID": fire.FOD_ID, "group": fire.group, "date": fire.date.date(), "fire_size_acres": fire.FIRE_SIZE,
                 "tile_lon": round(fire.LONGITUDE, 1), "tile_lat": round(fire.LATITUDE, 1),
                 "lightning_in_window": bool(counts), "flashes_in_window": sum(counts.values()),
                 "days_from_last_flash_to_discovery": (fire.date - flash_days[-1]).days if flash_days else None})
    if n % 50 == 0:
        print(f"    {n} of {len(check)} fires checked", flush=True)

per_fire = pd.DataFrame(rows)
TABLES.mkdir(parents=True, exist_ok=True)
per_fire.to_csv(TABLES / "experiment_lightning_check_pilot.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Compare the groups
# ---------------------------------------------------------------------------
summary = per_fire.groupby("group").agg(fires=("FOD_ID", "size"),
                                        with_lightning_in_window=("lightning_in_window", "sum"),
                                        share_with_lightning=("lightning_in_window", "mean"),
                                        median_flashes_when_any=("flashes_in_window", lambda s: s[s > 0].median()),
                                        median_days_from_last_flash=("days_from_last_flash_to_discovery", "median"))
summary.to_csv(TABLES / "experiment_lightning_summary_pilot.csv")
print(f"\nLightning in the fire's tile from {WINDOW_DAYS} days before discovery to the discovery day "
      "(wrote outputs/tables/experiment_lightning_summary_pilot.csv):")
print(summary.to_string(formatters={"share_with_lightning": "{:.1%}".format}))
lag = per_fire[per_fire.lightning_in_window & (per_fire.group == "natural (lightning)")].days_from_last_flash_to_discovery
print("Natural-cause fires with lightning: days from the last flash to discovery:",
      lag.value_counts().sort_index().astype(int).to_dict())
