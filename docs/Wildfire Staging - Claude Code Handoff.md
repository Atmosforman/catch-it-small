# Handoff: Catch It Small (15.774 Final Project)

Written Nov 12, 2026, from a Claude chat session. Read this file first in any new Claude Code session.
The new session has no memory of the earlier chat. This file is the full context.

## 1. What this project is

- **Course:** MIT 15.774 AI for Operations, Fall 2026. Team final project.
- **Title:** Catch It Small: Staging California Fire Engines with Satellite-Driven Ignition Forecasts.
- **Design:** predict-then-optimize.
  1. Forecast the probability of a new wildfire ignition for each 4 km grid cell and day.
  2. Choose where to stage K mobile engines each morning to cover the most forecast risk within 20 minutes.
  3. Replay the 2024 and 2025 fire seasons and compare against baselines.
- **Source documents (keep copies in the project folder):** the proposal PDF and the course syllabus PDF.

## 2. Deadlines

| Date | Item |
|---|---|
| Nov 20 | Project office hours (recitation). Bring label-validation results and open questions. |
| Nov 25 | Internal gate: core backtest complete. Decide on the CNN stretch goal. |
| Dec 4 | Presentation slides due. Project office hours. |
| Dec 7 and 9 | Presentations |
| Dec 9 | Final report due (10 to 15 pages) |

## 3. How to work with Elliot

- Elliot is a senior product manager. He understands software concepts but is not a proficient coder. He is learning.
- Explain each step in plain language before you run it. Say what a script does and what output to expect.
- Write short, direct sentences. Give the result first, then the reason.
- State every assumption. Quantify where possible.
- Ask one question at a time.
- Never use synthetic or invented data in a result. If a download fails, stop and report it.

## 4. Status on Nov 12

- The plan was evaluated against the syllabus. No code exists yet. No data is downloaded.
- The earlier session could not run the build because it had no network access.
- Section 5 lists changes to the proposal. **The team accepted all of them on Nov 12 (must-fix and should-fix).** Where this file and the proposal PDF differ, this file is correct.

## 5. Changes to the proposal (accepted by the team, Nov 12)

Treat every item below as a requirement, not an option.

### Must fix (each one can invalidate the results)

| # | Problem in the proposal | Effect | Change |
|---|---|---|---|
| 1 | Candidate staging sites are the same CAL FIRE facilities that define fixed coverage `f_i`. | Every cell within 20 minutes of a site already has `f_i = 1`. Mobile engines add zero objective value. All policies tie. | Use a separate candidate set: road-accessible cell centers or towns, thinned to about 10 km spacing. Also test a version that gives credit for a second engine in covered cells on high-risk days. |
| 2 | Labels use all VIIRS satellites. NOAA-20 and NOAA-21 add overpasses in later years. | Detections rise in the 2024 to 2025 test years for reasons unrelated to fire. Train and test labels do not match. | Build labels from S-NPP only, for all years. Use the USFS fire records as a second label set for 2012 to 2020. |
| 3 | The backtest says "that morning's forecast", but gridMET is observed same-day weather. | Leakage. The value of daily re-staging is overstated. | Run two versions. Same-day weather = upper bound ("perfect weather forecast"). Prior-day weather = realistic case. Report both. |

### Should fix

- **Label meaning.** Satellites mostly detect fires that are still burning at an overpass. The target is "fires that escaped quick containment", not all ignitions. State this in report section 3.
- **Jurisdiction.** The facilities file excludes federal and local stations. Limit cells to CAL FIRE's State Responsibility Area (SRA). If not, national forest land looks uncovered.
- **Weights.** `w_i` = homes in the cell gives wildland cells zero weight. Use `1 + homes within about 10 km`. Report weighted and unweighted coverage.
- **Baselines.** Run every baseline through the same optimizer with a different risk score. This isolates the value of the forecast. Add a perfect-foresight policy as the upper bound.
- **Calibration.** With weights in the objective, the optimizer needs relative probabilities, not only a ranking. Check and correct calibration.
- **Scale.** About 25,000 cells x 183 days x 14 seasons is about 64 million cell-days. Keep all positives, sample negatives (start at 2 percent), and recalibrate. Record the true counts for the report.
- **Drive times.** A statewide OSRM build needs Docker and more than 10 GB of RAM. Fallback: straight-line distance x 1.4 circuity factor at 35 mph. Run sensitivity on both numbers.
- **Prescribed burns.** The cropland filter does not remove forest pile burns in October and November. Check detections against CAL FIRE prescribed fire records if available, or flag as a limitation.
- **Fleet size.** Actual engine counts are not public. Test K = 5, 10, 20, 40.

## 6. Environment setup

1. Create the project folder outside any cloud-synced folder, for example `~/Projects/wildfire-staging`. Raw data will be several GB.
2. Create a dedicated Python environment (Python 3.11, `venv` or conda).
3. Install: `pandas numpy scipy scikit-learn lightgbm xarray netCDF4 geopandas shapely pyproj rasterio pyarrow matplotlib pulp highspy jupyter`.
4. Initialize git. Add `data/` to `.gitignore`.
5. Folder layout:

```
wildfire-staging/
  docs/        proposal, syllabus, this handoff
  data/raw/    downloads, never edited
  data/interim/
  data/processed/
  src/         one numbered script per pipeline step
  notebooks/   exploration only
  outputs/figures/   outputs/tables/
  report/
```

6. Every script logs input and output row counts. Fix all random seeds. Each step must rerun from raw data.

## 7. Data sources

Access details below are from the proposal and general knowledge. **Verify each one at download time.**

| Source | Use | Notes |
|---|---|---|
| NASA FIRMS VIIRS 375 m, S-NPP, 2012 to 2025 | Ignition labels | Archive download for the California bounding box. May need a free Earthdata login or a FIRMS map key. Elliot must create the account. |
| USFS FPA FOD 6th edition, 1992 to 2020 | Second label set, cause features, label validation | Large national file. Filter to California. |
| gridMET daily, 2012 to 2025 | Weather and fire danger features | Variables: vs, th, tmmx, rmin, vpd, pr, fm100, fm1000, erc, bi. One netCDF file per variable and year. Clip to California on load. |
| CAL FIRE Facilities for Wildland Fire Protection | Fixed coverage | Keep active engine stations. Drop decommissioned sites. |
| CAL FIRE State Responsibility Area boundary | Study area | Not in the proposal. Added by should-fix "Jurisdiction". |
| LANDFIRE fuel and vegetation, 30 m | Fuel features, cropland filter | Large raster. Resample to the 4 km grid (dominant class and class shares). |
| OpenStreetMap California roads | Drive times, distance-to-road feature | See drive-time fallback in section 5. |
| US Census 2020 blocks | Housing weights | Aggregate housing units to cells. |

## 8. Build plan

| Phase | Dates | Work | Output |
|---|---|---|---|
| 0. Setup | Nov 13 | Environment, folders, git | Working environment |
| 1. Data | Nov 13 to 16 | Download all sources. Build the 4 km grid aligned to gridMET. | Raw data, grid file, row counts per source |
| 2. Labels | Nov 16 to 19 | Cluster S-NPP detections in space and time. First detection = ignition. Remove persistent heat sources and cropland. Validate against FPA FOD for 2012 to 2020. | Label table. Detection rate by fire size class. False-detection rate. |
| 3. Features | Nov 18 to 20 | Weather (same-day and prior-day), 7- and 30-day lags, days since rain, fuel, roads, housing, calendar, past ignition rate. | Modeling table with sampled negatives |
| 4. Model | Nov 20 to 24 | Logistic regression baseline, then LightGBM. Train 2012 to 2022, tune 2023, test 2024 to 2025. | Precision-recall, calibration plot, capture rate in top-ranked cells, feature importance, lift over an ERC-only model |
| 5. Coverage | Nov 21 to 24 | Candidate sites (see must-fix 1). Drive-time or fallback matrix. Fixed coverage `f_i`. | Coverage matrix |
| 6. Optimization | Nov 24 to 28 | Maximal covering model in Python. Constraints: fleet K, site capacity. Then test move-distance, home-unit minimum, and backup coverage. | Solver code, daily staging plans |
| 7. Backtest | Nov 27 to Dec 1 | Replay 2024 and 2025 by day. Policies: fixed stations only, historical density, fire danger index, ML forecast (prior-day and same-day), perfect foresight, single seasonal plan. Sensitivity on K and the 20-minute threshold. Confidence intervals by resampling days. | Results table, sensitivity charts |
| 8. Slides | Dec 1 to 4 | Figures and deck | Slides for Dec 4 |
| 9. Report | Dec 4 to 9 | Write and edit, 10 to 15 pages | Final report |

**Gate on Nov 25.** Start the CNN stretch goal only if phases 1 to 5 are complete and the first backtest numbers exist. If not, describe the CNN as future work.

## 9. Final report requirements (from the syllabus)

Build each deliverable below during the matching phase. Do not leave them for the writing week.

| Section | Syllabus questions | Deliverable | Phase |
|---|---|---|---|
| 1. Problem and importance | What is the problem? Why is it important? Company partner? | Problem statement. No company partner; the decision maker is a CAL FIRE duty chief or Cal OES coordinator. | Done in proposal |
| 2. Dataset | Where acquired? Which and how many features? How many data points? Why a good dataset? | Data dictionary table: source, fields, feature count, row count, date range. Total cell-days, positives, and positive rate before and after sampling. | 1, 3 |
| 3. Data quality | Quality? Missing values? Outliers? | Label validation against FPA FOD by size class. Cloud, smoke, and overpass gaps. Treatment of August 2020 lightning days (kept, evaluated separately). Statement of label meaning. | 2 |
| 4. Predictive model | Which models? Why right? Results? Why does it make sense and is it accurate? | Model comparison table. Precision-recall and calibration plots. Top-cell capture rate. Feature importance with a plain-language check against fire science. Lift over ERC-only. | 4 |
| 5. Decision problem | What decision, and who acts? Formulation? Do decisions make sense? Implications? | Formulation with the must-fix 1 change. Staging maps for one Red Flag day and one calm day. Comparison with the June 2025 Cal OES pre-positioning in Los Angeles County. Backtest table and sensitivity. | 6, 7 |
| 6. Conclusion | How can agencies use this? Future work? | Daily staging tool and uncovered-risk map. Future work: fire growth and containment model, CNN spread model, adaptive policy (links to the reinforcement learning sessions). | 9 |

**Page budget (15 pages maximum):** about 1.5 for section 1, 2 for section 2, 2 for section 3, 3.5 for section 4, 4 for section 5, 1 for section 6, 1 for references. Move extra tables to an appendix only if the course allows one.

## 10. Open items

1. Elliot creates the FIRMS or Earthdata account.
2. Check whether the course allows an appendix beyond 15 pages.
3. Confirm the 20-minute standard with a citable source.

## 11. First prompt for the new session

> Read `docs/` (handoff, proposal, syllabus). Then do phase 0: create the environment and folder layout, and explain each step before you run it. Stop after phase 0 and show me the plan for phase 1 downloads, with file sizes.
