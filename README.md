# Catch It Small

MIT 15.774 final project. Forecast daily wildfire ignition risk on a 4 km California grid, then stage mobile fire engines to cover the most risk within 20 minutes.

**Teaching team:** go to [Reproduce our results](#reproduce-our-results). It lists the commands that rebuild every number in the report.

Read `docs/Project Status.md` first. It holds the decisions made, the current status, the known limitations and the next steps.

Then read `docs/Wildfire Staging - Claude Code Handoff.md`. It holds the full plan and the accepted changes to the proposal. Where the two differ, the status file is correct.

`docs/Known Limitations - Labels.md` records what the satellite labels can and can't support, with the evidence, and the decision to train on June to September.

## Setup

You need:

- Python 3.13 (we used 3.13.15).
- At least 8 GB of memory. The statewide steps peak at 7.6 GB. The optional run on every row (`full`) needs 16 GB.
- About 30 GB of free disk for the full rebuild, or about 1 GB for the quick path (the zip plus its contents).
- macOS or Linux. We ran on macOS and on Linux (GitHub Codespaces); both gave identical results.

```
git clone https://github.com/Atmosforman/catch-it-small.git
cd catch-it-small
python3.13 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.lock.txt
```

`requirements.lock.txt` pins every package version. Run every script from the project folder with `.venv/bin/python -I src/<script>.py`.

## Reproduce our results

The data is not in git: the raw downloads are 23.8 GB. You can rebuild it in two ways.

- **Quick path (about 2 hours).** Download our processed tables and rerun the model, the staging and the backtest. This rebuilds every number in the report.
- **Full path (1 to 2 days).** Download the raw data from the public sources and run every step.

Every random seed is fixed, so a rerun on the same data gives the same numbers. Each step writes its tables to `outputs/tables/` and its figures to `outputs/figures/`. Those folders are in git with our results, so `git diff outputs/` after a rerun shows any difference.

### Which runs the report uses

| Run name | What it is | Used for |
|---|---|---|
| `statewide_recorded_stage2` | **Main run.** Statewide, recorded-wildfire label, stage 2 features, LightGBM, one shared fleet of K = 42 engines | Headline numbers; step 13 seasonal plans (the recommended spring plan) |
| `statewide_recorded_stage2_full` | The main run trained on every row instead of a 10% sample of no-fire rows | Check that the sample does not change the result |
| `statewide_recorded_stage2_lightning` | The main run plus lightning features | Lightning test |
| `pilot_recorded_stage2` | Pilot region (four CAL FIRE units), stage 2 | Pilot results |
| `pilot_recorded`, `pilot_recorded_holidays`, `pilot_recorded_recreation`, `pilot_recorded_recreation_holidays` | Pilot region, earlier feature sets | Holiday and recreation tests |
| `pilot_satellite` | Pilot region, satellite label | Comparison case |

`docs/Project Status.md` ("Final status and answers for the deck and report") names the table behind each number.

### Quick path: start from the processed tables

1. Download [`catch-it-small-data.zip`](https://mitprod-my.sharepoint.com/:u:/g/personal/eforman_mit_edu/IQBY7c7tckEBT7Ui_OhqPxrkAX4yjUsYBK_g5eohZDbu5I4?e=RVU1t9) (315 MB; 411 MB unzipped; all from public sources). The link needs no sign-in. From a terminal in the project folder, run:

   ```
   curl -L -c /tmp/cookies -b /tmp/cookies -o catch-it-small-data.zip "https://mitprod-my.sharepoint.com/:u:/g/personal/eforman_mit_edu/IQBY7c7tckEBT7Ui_OhqPxrkAX4yjUsYBK_g5eohZDbu5I4?e=RVU1t9&download=1"
   ```

   Check the download: `shasum -a 256 catch-it-small-data.zip` must print `f826763f0847aca18554fcab33c302366b89d201274b56d2809c366f494093bc`.
2. Unzip it in the project folder: `unzip catch-it-small-data.zip`. It holds the 18 input tables in `data/processed/` (steps 02 to 10) and `data/interim/fpa_fod_ca_matched.parquet` (step 05). It holds no forecasts, models or staging plans. Steps 09 and 11 rebuild those.
3. Run the main result (about 1.5 hours). Step 13 compares one plan per summer with a new plan every day, including the spring plan the report recommends:

   ```
   .venv/bin/python -I src/09_train_model.py recorded stage2 statewide
   .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2 statewide
   .venv/bin/python -I src/13_seasonal_plans.py
   ```

4. Optional. Run the other report runs. Each pair of step 09 and step 11 takes the same arguments.

   ```
   .venv/bin/python -I src/09_train_model.py recorded stage2_lightning statewide
   .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2_lightning statewide
   .venv/bin/python -I src/12_compare_runs.py statewide_recorded_stage2 statewide_recorded_stage2_lightning
   ```

   ```
   .venv/bin/python -I src/09_train_model.py recorded stage2
   .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2
   ```

   For the other pilot runs, replace `stage2` with `holidays`, `recreation` or `recreation_holidays`, or use `satellite` alone. The run on every row adds the argument `full` and needs 16 GB of memory:

   ```
   .venv/bin/python -I src/09_train_model.py recorded stage2 statewide full
   .venv/bin/python -I src/11_stage_and_backtest.py recorded stage2 statewide full
   ```

5. Compare `outputs/tables/` with the committed version: `git diff --stat outputs/`.

### Full path: start from the public sources

Run these steps in order. The [pipeline steps](#pipeline-steps) table explains each one. No step needs an account, a login or an API key.

```
# 1. Raw data (23.8 GB; the gridmet group takes several hours)
.venv/bin/python -I src/01_download.py core
.venv/bin/python -I src/01_download.py other
.venv/bin/python -I src/01_download.py gridmet
.venv/bin/python -I src/01_download.py verify

# 2. Grid and labels
.venv/bin/python -I src/02_build_grid.py
.venv/bin/python -I src/03_build_ignitions.py
.venv/bin/python -I src/04_flag_land_cover.py
.venv/bin/python -I src/05_validate_labels.py
.venv/bin/python -I src/06_define_labels.py

# 3. Roads, recreation places and features (run each for pilot, then statewide)
.venv/bin/python -I src/07_extract_roads.py pilot
.venv/bin/python -I src/07_extract_roads.py statewide
.venv/bin/python -I src/07b_extract_recreation.py pilot
.venv/bin/python -I src/07b_extract_recreation.py statewide
.venv/bin/python -I src/08_build_features.py pilot
.venv/bin/python -I src/08_build_features.py statewide

# 4. Drive times and fleet size
.venv/bin/python -I src/10_build_coverage.py pilot
.venv/bin/python -I src/10_build_coverage.py statewide
.venv/bin/python -I src/10b_ground_fleet_size.py

# 5. Lightning (optional; only the lightning test uses it; the download takes about a day)
.venv/bin/python -I src/01b_download_lightning.py
.venv/bin/python -I src/08b_add_lightning.py statewide
```

Then run the model, staging and backtest commands from the quick path, steps 3 and 4.

The experiments in `src/experiments/` support single decisions in `docs/`. Run each with `.venv/bin/python -I src/experiments/<name>.py`. Each script header names its inputs and the document it belongs to.

**Expect small differences on the full path.** Some sources are live and change over time: the OpenStreetMap file (we used the Geofabrik extract of 2026-11-12), the CAL FIRE map layers and the NASA FIRMS fire detections. A download today can give slightly different roads, stations and labels. `data/raw/manifest.csv` records the size and SHA-256 checksum of every file we used. Compare it with your own manifest to find any changed source. The quick path avoids this problem.

## Build order

The teaching team asked us to prove the method on a small case first. The build has three stages:

1. **Pilot.** One region, one decision day. The region is four CAL FIRE units in the central Sierra foothills: Nevada-Yuba-Placer, Amador-El Dorado, Tuolumne-Calaveras and Madera-Mariposa-Merced (1,033 SRA-majority cells).
2. **Add time.** The same region, with the full 2024 to 2025 backtest.
3. **Add space.** Statewide, with the same code and the region filter off.

The model trains on June to September. October and November are held out. `docs/Known Limitations - Labels.md` gives the reasons.

## Pipeline steps

Each script starts with a plain-language header: what it does, its inputs, its outputs and how to run it.

| Step | Script | What it does |
|---|---|---|
| 01 | `src/01_download.py` | Downloads all raw data (about 23.8 GB) and records each file in `data/raw/manifest.csv`. Run the groups `core`, `other` and `gridmet`. The `gridmet` group takes several hours. Then run `verify` to recheck the size, checksum and content of every file. |
| 01b | `src/01b_download_lightning.py` | Stage 3. Downloads NOAA daily lightning flash counts for each 0.1-degree tile that holds a study cell, 2012 to 2020 (1,884 tiles statewide, 16,956 requests, about a day). Runs after step 02. Saves each answer, so it can stop and restart. Run it under `caffeinate` so the Mac stays awake. Writes `data/interim/lightning_tiles_daily_<region>.parquet`. |
| 02 | `src/02_build_grid.py` | Builds the 4 km California grid aligned to gridMET (24,842 cells) with each cell's SRA, federal and local jurisdiction shares and its CAL FIRE unit. Marks the pilot region. Writes `data/processed/grid.parquet` and two check maps. |
| 03 | `src/03_build_ignitions.py` | Filters the satellite detections and clusters them in space and time into fire events (43,114). The first detection of each event is the ignition. Rule-based, no trained model. |
| 04 | `src/04_flag_land_cover.py` | Reads the LANDFIRE fuel map around each event's ignition point and flags events that start on cropland (7,890). Adds columns, removes nothing. |
| 05 | `src/05_validate_labels.py` | Checks the fire events against USFS fire records for 2012 to 2020: detection rate by fire size, timing, unmatched events, fragmentation, and the effect of the cropland flag. Tables go to `outputs/tables/`. |
| 06 | `src/06_define_labels.py` | Flags events next to a recorded prescribed fire or pile burn (979). Marks the main labels (June to September) and the autumn holdout (October and November, not used for training). Writes `data/processed/ignition_labels.parquet`, the label-quality tables by season, and the label counts per CAL FIRE unit. |
| 07 | `src/07_extract_roads.py` | Reads the OpenStreetMap file once and keeps the drivable roads of the region plus a 30 km margin (1,086,076 road pieces for the pilot; 3,282,548 statewide). The region is the argument: `pilot` (default) or `statewide`. Takes about 10 minutes; statewide peaks at 1.4 GB of memory. |
| 07b | `src/07b_extract_recreation.py` | Reads the OpenStreetMap file once and keeps outdoor recreation places in the region plus a 30 km margin: campgrounds, picnic sites, fire rings and barbecue spots, trailheads and boat launches (4,946 for the pilot; 14,275 statewide). The region is the argument: `pilot` (default) or `statewide`. Takes 5 to 15 minutes. |
| 08 | `src/08_build_features.py` | Builds the feature table: one row per study cell per day, June to September, 2012 to 2025. Prior-day weather, stage 2 columns (3-day and 7-day weather means, days since rain, and each cell's past fire rate from the 10 seasons before the row's year), fuel, housing, roads, calendar, holiday flags (July 3 to 5, Labor Day weekend), recreation counts near each cell, holiday-by-place columns and two labels: recorded wildfires (2012 to 2020 only) and satellite fire events. Pilot region: 1,764,364 rows; 4,326 with a recorded wildfire, 369 with a satellite event. The region is the argument: `pilot` (default) or `statewide`. Statewide stops in 2020: 7,928,658 rows, 14,901 with a recorded wildfire; about 2 minutes, peak memory footprint 7.6 GB. |
| 08b | `src/08b_add_lightning.py` | Stage 3. Adds four lightning columns per row: flashes in the cell's tile the day before, and in its 9-tile block the day before and over the past 3 and 7 days. Days are UTC, so the forecast never sees its own day. Writes `data/processed/lightning_<region>.parquet` in the feature table's row order (step 08's file stays unchanged). Empty after 2020. The region is the argument: `pilot` (default) or `statewide`. About 10 seconds. |
| 09 | `src/09_train_model.py` | Trains five forecasts (base rate, fire danger only, historical map, logistic regression, LightGBM). Takes the label as an argument: `recorded` (default; train 2012 to 2017, tune 2018, test 2019 to 2020) or `satellite` (train 2012 to 2022, tune 2023, test 2024 to 2025). An optional second argument picks the feature set: `base` (default), `holidays`, `recreation`, `recreation_holidays` or `stage2` (recreation plus recent-weather means, days since rain and the past fire rate). Writes test scores with confidence intervals, calibration, feature importance and the predictions, named `<region>_<label>` (plus `_<feature set>` when it is not `base`). Takes about 7 minutes. Stage 3: a third argument `statewide` (recorded label only) trains on all fire rows plus 10% of no-fire rows, weighted 10; feature set `stage2_lightning` adds the step 08b columns. Statewide takes about 1 hour and peaks at 5.7 GB. A fourth argument `full` trains on every row (run name ends `_full`); it needs more than 8 GB, so it ran in GitHub Codespaces (`.devcontainer/`, 110 minutes, peak 7.4 GB). |
| 10 | `src/10_build_coverage.py` | Builds the road network, places candidate staging sites on a 10 km lattice, and computes drive times from every site and fire station to every study cell. Marks the cells a station already reaches. The region is the argument: `pilot` (default) or `statewide`. Statewide: 27.5 million road nodes, 2,021 sites, 822 stations; about 6 minutes, peak memory footprint 5.6 GB. |
| 10b | `src/10b_ground_fleet_size.py` | Grounds the fleet size K in CAL FIRE's 2026-27 budget (356 engines, 42 surge engines; `docs/CA_StateBudget26-27_CALFIREENGINES.pdf`). Splits them across units by share of state stations, SRA area, summer fires and population. Gives K = 8 to 12 for the pilot region (option A: engines moved in from other units). Takes about 1 minute. |
| 11 | `src/11_stage_and_backtest.py` | Solves the staging model (place K engines to cover the most risk within 20 minutes), shows one decision day, and replays the test years for seven staging policies. Takes the same arguments as step 09. The recorded run also counts large fires within reach. Baseline K = 8 (grounded by step 10b); K = 12 grounded upper value; K = 20 and 40 upside, with a table of extra fires per added engine and a rough cost (`backtest_upside_<run>.csv`). Plans use the weight 1 + log(1 + homes within 10 km) (main since Nov 23). At the baseline K it also builds plans with no weight and with the handoff weight 1 + homes as sensitivities. Writes a by-unit table (`backtest_by_unit_<run>.csv`). Stage 3: a third argument `statewide` stages one shared fleet of K = 42 (all surge engines), with K = 21 and 84 as sensitivities; about 20 minutes per run. |
| 12 | `src/12_compare_runs.py` | Compares two runs (for example `pilot_recorded` and `pilot_recorded_holidays`) on the same test days, overall and on holiday days, with paired confidence intervals. Puts the two backtests side by side. |
| 13 | `src/13_seasonal_plans.py` | Main run only. Compares one plan per summer with a new plan every day. Replays nine policies on the test summers, including the spring LightGBM plan the report recommends: the step 09 model run before June 1 with typical weather in place of the summer's real weather. Writes `seasonal_plans_<run>.csv` (fires within reach, with 90% intervals against the daily plan), a table by weather year, the sites of each seasonal plan and how often the daily plans keep each site. Checks that it reproduces step 11's daily, perfect, stations-only and map results. Added Dec 8, after the presentation. |

Experiments are in `src/experiments/`. They are not pipeline steps. Each one supports a team decision and names the document it belongs to.

## Layout

| Folder | Contents |
|---|---|
| `docs/` | Proposal, CAL FIRE budget extract, handoff, project status, known limitations |
| `data/raw/` | Downloads. Never edited. Not in git, except `manifest.csv` (size and checksum of every file). |
| `data/interim/` | Intermediate files. Not in git. |
| `data/processed/` | Final tables for modeling. Not in git. |
| `src/` | One numbered script per pipeline step |
| `notebooks/` | Exploration only |
| `outputs/figures/`, `outputs/tables/` | Results for the slides and report |
| `report/` | Final report |

## Rules

- Every script logs its input and output row counts.
- Every random seed is fixed.
- Every step can rerun from the raw data.
- No synthetic data in any result. If a download fails, stop and report it.
