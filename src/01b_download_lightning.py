"""Step 01b: download daily lightning counts for every study tile in California.

WHY THIS STEP EXISTS
    The team decided on 2026-11-23 that the statewide run (stage 3) includes
    lightning. Lightning causes 13% of California's large summer fires, so a
    forecast may gain from knowing where lightning struck the days before.
    This step only downloads. A later step turns the counts into features.

THE DATA
    NOAA's Severe Weather Data Inventory (SWDI) publishes daily counts of
    cloud-to-ground lightning flashes for each 0.1-degree tile (about 11 km by
    9 km), from the Vaisala National Lightning Detection Network (NLDN). It is
    free, with no login. Experiment 02 checked it against lightning-caused
    fires (see docs/Project Status.md, "Lightning check").
        https://www.ncei.noaa.gov/swdiws/csv/nldn/<start>:<end>?stat=tilesum:<lon>,<lat>
    One request returns one tile for up to one year. Days with no lightning
    are left out of the answer. The days are UTC days, not California days.

WHAT IT DOES
    1. Finds the tiles: the 0.1-degree tile that holds the center of each
       study cell (SRA-majority cells). Statewide that is 1,884 tiles.
    2. Asks the service for each tile and each year, 2012 to 2020, one
       request at a time with a short pause. 16,956 requests, about 16 to 25
       hours.
    3. Saves each answer as its own file. A rerun skips files already saved,
       so the step can stop and restart at any time without losing work.
    4. A failed request is retried 5 times, then listed and skipped. Run the
       step again to fill the gaps.
    5. When every answer is saved, it combines them into one table.

HOW TO RUN IT (from the project folder)
    .venv/bin/python -I src/01b_download_lightning.py            statewide
    .venv/bin/python -I src/01b_download_lightning.py pilot      pilot region only

    For the long statewide run, keep the Mac awake and plugged in:
    nohup caffeinate -ims .venv/bin/python -I src/01b_download_lightning.py > data/raw/lightning/download.log 2>&1 &

INPUTS
    data/processed/grid.parquet     (step 02) grid cells with their SRA share and pilot flag

OUTPUTS
    data/raw/lightning/<year>/<lon>_<lat>.csv          one saved answer per tile and year (not in git)
    data/interim/lightning_tiles_daily_<region>.parquet one row per tile and day with lightning:
                                                       tile_lon, tile_lat, day (UTC), flashes

LIMITS
    - Counts flashes in the tile only. A strike just over the tile edge is in
      the next tile.
    - Tile counts only. Single strikes are restricted to NOAA staff.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "raw" / "lightning"
INTERIM = ROOT / "data" / "interim"
SERVICE = "https://www.ncei.noaa.gov/swdiws/csv/nldn"
HEADERS = {"User-Agent": "Mozilla/5.0 (research data download script)"}   # generic, no personal details
YEARS = range(2012, 2021)        # the recorded-wildfire label covers 2012 to 2020
PAUSE_SECONDS = 0.5              # pause between requests, to be polite to the service
ATTEMPTS = 5                     # tries per request before it is listed as failed
REGION = sys.argv[1] if len(sys.argv) > 1 else "statewide"
assert REGION in ("statewide", "pilot"), "region must be 'statewide' or 'pilot'"

# ---------------------------------------------------------------------------
# 1. The tiles: one 0.1-degree tile per study cell center
# ---------------------------------------------------------------------------
grid = pd.read_parquet(ROOT / "data" / "processed" / "grid.parquet")
study = grid[grid.sra_frac > 0.5]
if REGION == "pilot":
    study = study[study.pilot_region]
tiles = sorted(set(zip(np.round(study.lon, 1), np.round(study.lat, 1))))
requests_total = len(tiles) * len(YEARS)
print(f"Region: {REGION}. Study cells: {len(study):,}. Tiles: {len(tiles):,}. "
      f"Requests for {YEARS[0]} to {YEARS[-1]}: {requests_total:,}", flush=True)


# ---------------------------------------------------------------------------
# 2. Ask the service for each tile and year
# ---------------------------------------------------------------------------
def answer_path(lon, lat, year):
    """Where the answer for one tile and year is saved."""
    return CACHE / str(year) / f"{lon:.1f}_{lat:.1f}.csv"


def download(lon, lat, year):
    """Save one tile's daily flash counts for one year. Returns True on success.

    A good answer starts with a "DAY,..." header (lightning on some days) or
    with "summary" (no lightning all year), and always ends with the summary
    block. Anything else is treated as a failure and retried.
    """
    start, end = f"{year}0101", f"{year + 1}0101"          # the end day is not included
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = requests.get(f"{SERVICE}/{start}:{end}", params={"stat": f"tilesum:{lon:.1f},{lat:.1f}"},
                             headers=HEADERS, timeout=180)
            text = r.text
            if r.status_code == 200 and text.startswith(("DAY,", "summary")) and "\ncount," in text:
                path = answer_path(lon, lat, year)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(text)
                tmp.rename(path)           # written in two steps, so a stop never leaves half a file
                return True
            problem = f"HTTP {r.status_code}: {text[:120]!r}"
        except requests.RequestException as e:
            problem = repr(e)[:160]
        time.sleep(10 * attempt)           # wait longer after each failure
    print(f"  FAILED after {ATTEMPTS} tries: tile {lon:.1f},{lat:.1f} year {year} ({problem})", flush=True)
    return False


for year in YEARS:
    (CACHE / str(year)).mkdir(parents=True, exist_ok=True)
todo = [(lon, lat, year) for year in YEARS for (lon, lat) in tiles if not answer_path(lon, lat, year).exists()]
print(f"Already saved: {requests_total - len(todo):,}. To download: {len(todo):,}", flush=True)

failed = []
started = time.time()
for n, (lon, lat, year) in enumerate(todo, start=1):
    if not download(lon, lat, year):
        failed.append((lon, lat, year))
    time.sleep(PAUSE_SECONDS)
    if n % 100 == 0 or n == len(todo):
        per_request = (time.time() - started) / n
        hours_left = per_request * (len(todo) - n) / 3600
        print(f"{time.strftime('%Y-%m-%d %H:%M')}  {n:,} of {len(todo):,} done (year {year}), "
              f"{per_request:.1f} s each, about {hours_left:.1f} hours left, failed so far: {len(failed)}", flush=True)

if failed:
    raise SystemExit(f"\n{len(failed)} requests failed. Run the step again to fill the gaps. "
                     "The table is built only when every answer is saved.")

# ---------------------------------------------------------------------------
# 3. Combine the saved answers into one table
# ---------------------------------------------------------------------------
rows = []
for year in YEARS:
    for lon, lat in tiles:
        for line in answer_path(lon, lat, year).read_text().splitlines():
            if line[:2] == "20":                          # data lines start with the year
                day, _, _, count = line.split(",")
                rows.append((lon, lat, day, int(count)))
table = pd.DataFrame(rows, columns=["tile_lon", "tile_lat", "day", "flashes"])
table["day"] = pd.to_datetime(table.day)
INTERIM.mkdir(parents=True, exist_ok=True)
out = INTERIM / f"lightning_tiles_daily_{REGION}.parquet"
table.to_parquet(out, index=False)
print(f"\nWrote {out.relative_to(ROOT)}: {len(table):,} tile-days with lightning, "
      f"{table.flashes.sum():,} flashes in total.")
print("Flashes per year:", table.groupby(table.day.dt.year).flashes.sum().to_dict())
