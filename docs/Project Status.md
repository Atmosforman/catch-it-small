# Project Status: Catch It Small

Status date: 2026-12-08 (final status: all three stages done; the cloud run on every row confirms the stage 3 result; on Dec 8, after the presentation, the team chose the spring LightGBM seasonal plan as its recommendation, from step 13; answers for the deck and report below). Update this file when a decision or a phase changes.

Read `Wildfire Staging - Claude Code Handoff.md` for the full plan. Where this file and the handoff differ, this file is correct.

## Summary

- **The team chose option 1A on 2026-11-18.** The model now trains on official wildfire records (USFS FPA FOD) instead of satellite fire events.
- **Holiday features add nothing measurable in the pilot.** LightGBM never uses them, and no staging result changes. See "Holidays (option 1C, part)" below.
- **Public lightning data exists for 2012 onward and is accurate, but it is not worth adding to the pilot.** Lightning causes 5% of the pilot's summer fires, and a morning forecast can see only about a quarter of those coming. It may be worth it statewide. See "Lightning check" below.
- **Recreation places improve the forecast slightly, but not the staging.** Campgrounds and similar places raise logistic regression's top-10% capture from 50.2% to 51.7%. No backtest result moves by more than one fire. Holiday-by-place columns add nothing. See "Recreation places" below.
- **The forecast is now strong.** On the test years 2019 and 2020 (741 recorded wildfires), the top 10% of cells each day hold 50% of the fires. A map of past fire rates holds 41%. The difference is clear in every resample.
- **Staging gains little from it.** With 10 mobile engines, the forecast-driven plans reach 671 of 741 fires, and a fixed seasonal plan reaches 672. 656 start within reach of a station anyway.
- **The forecast is mostly about place.** Weather gives 11% of the model's gain. Population and road length give 45%.
- **The main finding (team accepted on 2026-11-23, if it holds after stage 2):** in summer, where engines wait matters more than which day they move.
- **Stage 3 result (2026-11-26):** statewide, one shared fleet of 42 engines reaches 2,212 of 2,538 test-year fires with daily LightGBM plans, against 2,166 for a fixed seasonal plan (+46, interval +31 to +60) and 1,995 for stations alone. Lightning was tested and failed its pre-set rule. See "Stage 3 result" below.
- **Recommendation changed (2026-12-08): one plan per summer, built in spring by the LightGBM model.** Step 13 replays seasonal plans. The plan the deck reported (2,215 fires) sums the same summer's forecasts, so it needs hindsight. A spring plan, run before June 1 with typical weather, reaches 2,219 fires with mean weather and 2,192 with each past summer's weather averaged. The daily plan reaches 2,212. See "Seasonal plans and the spring plan (Dec 8)" below.
- **Cloud check (2026-11-27):** training on every row instead of the 10% sample gives the same result (2,213 against 2,212 fires at K = 42; ROC AUC 0.8449 against 0.8451). See "Cloud run" below.
- **The analysis is complete.** "Final status and answers for the deck and report" below answers the final project questions 2 to 4.
- **Gate decisions (2026-11-24):** the main run uses the stage 2 features and LightGBM. The two negative staging experiments stay out of the model. The report covers one unit. The what-if agent is dropped. The team will write its own wording of the main finding. See "Main finding: context for the team's wording" below.
- The satellite results from November 15 are kept and reproduce exactly. They are the comparison case.
- The model covers June to September only.

## Final status and answers for the deck and report (Nov 27)

**Status.** The analysis is done. All three stages ran: the pilot (one region, one decision day), the pilot backtest, and statewide. The main run is stage 2 LightGBM statewide, trained on all fire rows plus 10% of no-fire rows, with one shared fleet of K = 42 engines. A cloud run on every row confirms it. No analysis step is open. What remains is the deck (Dec 4) and the report (Dec 9).

**Headline numbers (statewide, test years 2019 and 2020).**

| Measure | Value |
|---|---|
| Forecast ROC AUC (LightGBM) | 0.845 (every row: 0.845) |
| Fires in the top 10% of cells each day | 53.3% (historical map 37.4%; random 10%) |
| Fires within 20 minutes, 42 engines, of 2,538 | 2,212 (every row: 2,213) |
| Gain over the fixed seasonal plan (historical map) | +46 (90% interval +31 to +60); every row +47 (+32 to +62) |
| Stations alone | 1,995 |
| Perfect foresight (ceiling) | 2,452 |
| Recommended plan (Dec 8): one plan per summer, built in spring by LightGBM | 2,219 with mean weather (+7 against daily, −5 to +19); 2,192 with past summers' weather averaged (−20, −31 to −9) |

The answers below use the main run unless they say otherwise. Every number comes from a table in `outputs/tables/` or from a section of this file.

### 2. The dataset

**a. Where did you acquire the data?** All sources are public and free. 164 files, 23.85 GB, each recorded with a checksum in `data/raw/manifest.csv`:

| Data | Source | Used for |
|---|---|---|
| Recorded wildfires, 1992 to 2020 | USFS Fire Program Analysis Fire-Occurrence Database (FPA FOD) | The label, the past fire rate, causes |
| Daily weather and fire danger, 4 km | gridMET (University of Idaho), 140 files | Weather features and the grid itself |
| Satellite fire detections | NASA FIRMS, VIIRS S-NPP | The first label (replaced Nov 18); a second outcome |
| Fuel and vegetation | LANDFIRE 2016 (fuel models and vegetation type) | Fuel shares per cell |
| Housing and population | US Census 2020 blocks | Homes near each cell, plan weight |
| State Responsibility Area, unit boundaries, fire stations, prescribed burns | CAL FIRE | Study area, units, station coverage, burn flag |
| Roads and recreation places | OpenStreetMap, California extract | Drive times, road features, campgrounds and trailheads |
| Lightning flash counts, 2012 to 2020 | NOAA Severe Weather Data Inventory (lightning network tile counts) | Lightning test (stage 3) |
| Fleet size | Governor's Budget Summary 2026-27 | K = 42 surge engines |

**b. What features did you have access to? How many?** We built 57 candidate features and tested them in measured steps. The main model uses 44:

| Group | Count | Examples |
|---|---|---|
| Prior-day weather | 11 | Maximum temperature, humidity, vapor pressure deficit, wind, rain, fuel moisture, ERC, burning index |
| Recent weather | 9 | 3-day and 7-day means of ERC, VPD, temperature and wind; days since rain |
| Calendar | 2 | Day of year, day of week |
| Cell traits | 15 | SRA share, 8 fuel shares, homes in the cell and within 10 km, population, road distance and length |
| Recreation places | 5 | Campgrounds, picnic and fire sites, trailheads, boat launches within 10 km; distance to the nearest campground |
| Past fires | 2 | Recorded summer fires per season in the cell and within 10 km, from the 10 seasons before the row's year |

Tested and left out: 3 holiday flags and 3 holiday-by-place columns (no gain in the pilot), and 4 lightning columns (failed the pre-set rule statewide).

**c. How many data points did you have?** One row per study cell per day.

| | Statewide (main) | Pilot |
|---|---|---|
| Study cells (4 km, SRA-majority) | 7,221 | 1,033 |
| Days | 1,098 (June to September, 2012 to 2020) | 1,708 (2012 to 2025) |
| Rows (cell-days) | 7,928,658 | 1,764,364 |
| Rows with a recorded wildfire | 14,901 | 4,326 (2012 to 2020) |
| Train 2012 to 2017 | 5,285,772 rows, 10,667 fire rows | |
| Validation 2018 | 880,962 rows, 1,753 fire rows | |
| Test 2019 to 2020 | 1,761,924 rows, 2,481 fire rows (2,538 fires) | 741 fires |

Behind them: 72,994 recorded wildfires used to check the satellite label (step 05), and 996,493 satellite detections grouped into 43,114 fire events. Staging uses 2,021 candidate sites and 822 fire stations statewide.

**d. Why was this a good dataset for the problem?**
- **It records the fires the project is about.** "Catch It Small" is about reaching fires while they're small. FPA FOD records reported wildfires down to a fraction of an acre. Most are small: 2,223 of the 2,538 statewide test fires (88%) stayed under 10 acres. The satellite sees only 4% of recorded wildfires.
- **Everything lines up on one grid and one day.** gridMET's 4 km grid is the study grid, so weather, fuel, homes and fires meet in the same cell on the same day.
- **It covers enough history to learn and to test.** Nine summers, split by time: six to train, one to tune and two to test.
- **It supports the staging decision, not just the forecast.** Real roads give real drive times. Real stations show what is already covered. The state budget gives a real fleet size.
- **It is public and reproducible.** Every step reruns from the raw files.

### 3. Data quality, missing values and outliers

**a. How was the quality of the data?**
- **The first label was poor, so we changed it.** The satellite saw only 4.0% of recorded wildfires, and 47% of its summer events had no wildfire record (some were planned burns). With 59 test events, no model beat random by a clear margin. On Nov 18 we switched to the recorded wildfire label: ROC AUC rose from 0.546 to 0.819 with the same model.
- **The recorded label is strong but has limits.** It ends in 2020, so the test years are 2019 and 2020. 31% of pilot fires have no recorded cause. The test years were quieter than the training years (fire rate 0.14% of cell-days against 0.20%).
- **The features are complete.** The feature table has no missing values (step 08 checks, step 09 stops if any appear). gridMET has no gaps.
- **We checked the data against itself.** 4,000 lightning rows recomputed a second way match exactly. Lightning separates lightning-caused fires from others (83.9% against 7.0%). Two odd lightning years (2015 high, 2020 low) match real weather. Every pipeline rerun reproduces its earlier results exactly.
- **Some inputs are fixed in time.** Housing is from 2020 and roads from a 2026 map, used for all years. We used the 2016 fuel map so that later burn scars don't leak the answer.

**b. How did you deal with missing values?**
- **True zeros are set to 0.** A cell with no census block or road has 0 homes, 0 population and 0 km of road.
- **Rows without a label are left out.** The wildfire record ends in 2020, so the statewide table stops in 2020 instead of guessing later labels.
- **Missing causes keep the fire.** A fire with no cause still counts as a fire. It is left out only of the lightning-caused subset.
- **Days since rain has a cap.** If there is no rain since January 1, the count starts on December 31.
- **Lightning tiles outside the download count as 0.** This affected only the lightning test, which failed (limitation 16).
- **Nothing is filled by a model.** No value is imputed or made up.

**c. How did you deal with outliers?**
- **Real extremes stay in.** Big fire years, the 2015 storms, the August 2020 lightning siege and cells with many homes are real events. Removing them would hide the risk the model is meant to find.
- **The models are robust to them.** LightGBM splits on value order, so one extreme value can't pull the fit. For logistic regression, long-tailed counts (homes, population, roads, rain, recreation, past fires) are put on a log scale, and all features are standardized.
- **The plan weight is softened.** Homes within 10 km of a study cell run from 0 to about 455,000 statewide (median 756). The weight 1 + log(1 + homes) stops a few dense cells from outvoting the forecast.
- **Label noise is flagged, not deleted.** Satellite events on cropland (7,890) and next to prescribed burns (979) are flagged. The recorded label has none of these problems.

### 4. The predictive model and the analytics tools

**a. What models did you use?** Five forecasts, from simple to complex, then an optimization model:
1. **Base rate:** the same probability everywhere. A random ranking.
2. **Fire danger only:** logistic regression on yesterday's energy release component (ERC). What a duty chief already has.
3. **Historical map:** each cell's past fire rate, smoothed over 10 km. What a fixed seasonal plan would use.
4. **Logistic regression** on all 44 features, with an L2 penalty tuned on 2018.
5. **LightGBM** (gradient-boosted trees) on all 44 features, tuned on 2018 (16 leaves, at least 2,000 rows per leaf, early stopping).
6. **Staging: a maximal covering model.** It places K engines at candidate sites to cover the most forecast risk within 20 minutes, after counting what stations already reach. It is solved exactly with the HiGHS solver, about 0.2 seconds per day.
7. **Backtest:** every test day is replayed for seven policies, from stations only to perfect foresight. Intervals come from resampling test days, paired by day.

**b. Why were these the right tools?**
- **The baselines set the bar.** A forecast is only worth using if it beats what a chief already has (ERC) and a fixed seasonal plan (the map).
- **Logistic regression is the explainable benchmark.** Its weights can be read directly.
- **LightGBM fits this problem.** Fires are rare (0.2% of cell-days), the features mix scales, and risk depends on interactions (dry fuel near roads and homes). Trees handle all three without hand-built terms, and they train on 5.3 million rows in under two hours.
- **The covering model is the standard model for this decision.** CAL FIRE's question is where to wait so that the most risk is within reach. Maximal covering answers exactly that, and an exact solver means no plan is a heuristic guess.
- **The backtest measures the decision, not just the forecast.** A better ranking matters only if it puts engines nearer real fires.

**c. What results did you get?**

Forecast, statewide test years 2019 and 2020:

| Forecast | ROC AUC | Fires in the top 10% of cells each day |
|---|---|---|
| Base rate (random) | 0.500 | 10.9% |
| Fire danger only (ERC) | 0.489 | 9.8% |
| Historical map | 0.772 | 37.4% |
| Logistic regression | 0.835 | 53.0% |
| LightGBM | 0.845 | 53.3% (90% interval 51.6 to 55.2) |

Staging, 42 engines, fires within 20 minutes of 2,538:

| Policy | Fires reached |
|---|---|
| Stations only | 1,995 |
| Historical map, same plan every day | 2,166 |
| LightGBM, new plan every day | 2,212 |
| Perfect foresight (ceiling) | 2,452 |

Discussion points:
- **The forecast is strong.** LightGBM beats the map by 15.8 points in the top 10% (+13.9 to +17.6), in every resample.
- **Daily plans beat a fixed plan statewide:** +46 fires over two seasons (+31 to +60). In the pilot with 8 engines it was +9 (+3 to +15).
- **The gain is concentrated.** Four northern units (LNU, SHU, SKU, HUU) give 40 of the 46. TCU, the pilot unit, gains 0.
- **Place matters more than the day.** Stations alone reach 79% of fires. The past fire rate takes 61% of LightGBM's gain, and all weather about 11%. Yesterday's fire danger alone has no skill (ROC AUC 0.49), because summer is dry nearly everywhere.
- **Fleet size is the biggest lever.** Going from 42 to 84 engines adds 60 fires, more than the daily forecast adds over the fixed plan.
- **Large fires don't gain.** For fires of 10 acres or more, LightGBM and the map are within 1 fire.
- **Negative results, reported as findings:** holidays, lightning, escape weighting and busy-station backup added nothing measurable.
- **The ceiling is far away.** Perfect foresight reaches 240 more fires than LightGBM. A forecast of where fires start each day is the limit, not the optimizer.

**d. Why do we believe the model makes sense and is accurate?**
- **It is tested honestly.** The split is by time: train 2012 to 2017, tune 2018, test 2019 to 2020, scored once. Every feature uses only the day before or earlier. The past fire rate uses only earlier seasons. The 2016 fuel map has no later burn scars.
- **It is not overfit.** ROC AUC is 0.837 on training years, 0.834 on the tuning year and 0.845 on the test years.
- **It beats simple alternatives clearly,** in every resample of test days.
- **It is well calibrated where the fire rate is stable.** Predicted against observed fires is 1.00 on training years and 0.97 on 2018. On the quieter test years it is 1.35. That affects the size of the probabilities, not the ranking that staging uses.
- **What it learned makes sense.** Fires recur where they started before, near people and roads. That matches the fire record: only 9% of summer fires in the statewide study area have a natural cause.
- **The result is stable.** Training on every row gives the same answer as the 10% sample (ROC AUC 0.8449 against 0.8451; 2,213 against 2,212 fires). The pilot and statewide runs agree in direction. Every rerun reproduces exactly.
- **Its limits are stated.** See "Known limitations": the label ends in 2020, June to September only, engines are treated as free all day, and drive times ignore traffic.

## Deadlines

| Date | Event |
|---|---|
| Nov 20 | Project office hours. Bring label-validation results and open questions. |
| Nov 25 | Internal gate: core backtest complete. |
| Dec 4 | Presentation slides due. |
| Dec 7 and 9 | Presentations. |
| Dec 9 | Final report due (10 to 15 pages). |

## Decisions made

| Date | Decision | Reason |
|---|---|---|
| Nov 12 | Use Python 3.13. | It is the current version on the team laptop. The handoff named 3.11. |
| Nov 12 | Compute drive times from a local road network built from OpenStreetMap. Keep straight-line distance x 1.4 at 35 mph as a sensitivity check. | The routing engine in the handoff (OSRM) needs more memory than the 8 GB laptop has. |
| Nov 12 | Build and test on the laptop first. Run the heavy statewide jobs in the cloud later. | The laptop can't hold the statewide tables in memory. |
| Nov 12 | Use the 2016 LANDFIRE fuel map. | A newer map shows the burn scars of the 2024 to 2025 test fires. That leaks the answer. |
| Nov 12 | Training labels come from one source for all years: the S-NPP satellite. No mixed sources. | A change of label source between years would look like a change in fire activity. |
| Nov 13 | Train and report on June to September. Hold out October and November for a separate sensitivity run. | About 9 of 10 autumn events have no wildfire record. CAL FIRE's public burn record explains only 9% of them. See `Known Limitations - Labels.md`. |
| Nov 13 | Keep the prescribed-burn flag as a column for all months. | It is accurate. It removes no autumn event that has a wildfire record. |
| Nov 13 | Build in three stages: (1) pilot region, one decision day; (2) pilot region, full 2024 to 2025 backtest; (3) statewide. | Teaching team feedback: start with one region and one point in time, so the forecast and the optimizer are proven together before they scale. |
| Nov 13 | The pilot region is four CAL FIRE units in the central Sierra foothills: Nevada-Yuba-Placer (NEU), Amador-El Dorado (AEU), Tuolumne-Calaveras (TCU) and Madera-Mariposa-Merced (MMU). | No single unit has enough fire events (the best has 148 in 14 years). The four units have 370 and the best label quality in the state. |
| Nov 13 | Pilot features use prior-day weather only. Lags, days since rain, same-day weather and the past ignition rate wait for stage 2. | Teaching team feedback: add the time dimensions after the simple version works. |
| Nov 15 | Keep the split by time as in the handoff. | It matches the course material on sequential prediction. |
| Nov 18 | Option 1A: train on recorded wildfires (FPA FOD). One label source for all years. Split: train 2012 to 2017, validation 2018, test 2019 to 2020. This replaces the Nov 12 satellite label. | The satellite label had too few events for a forecast (59 test events). The same model scores ROC AUC 0.819 on recorded wildfires against 0.546 on satellite events. See `Decision - Forecast Signal Options.md`. |
| Nov 18 | Add holidays from option 1C on top of 1A, as a separate measured step. | July 4 has 2.3 times the fires of an average summer day (statewide, SRA-majority cells). The team named fireworks and outdoor recreation. |
| Nov 18 | Carry the recreation features into stage 2. Leave the holiday columns out. The main run stays on the base features until stage 2. | Recreation raised logistic top-10% capture by 1.5 points. Holidays and holiday-by-place columns added nothing. |
| Nov 18 | Do not add lightning to the pilot. | Lightning causes 5% of the pilot's summer fires. A morning forecast can see about a quarter of them. |
| Nov 23 | Treat the four office-hours questions as accepted: the recorded label with test years 2019 to 2020, the main finding, the region-then-statewide plan, and the June to September scope. | Team lead's instruction. |
| Nov 23 | Main finding: "where engines wait matters more than which day they move", if it holds after stage 2. | Team decision. |
| Nov 23 | The statewide run (stage 3) includes lightning. | The data is free and accurate. The download takes about 16.5 hours. |
| Nov 23 | Do not request a CAL FIRE burn permit extract. Autumn stays a held-out sensitivity run. | Team decision. |
| Nov 23 | The what-if agent stays open until after stage 2. The likely answer is no. | Team decision. |
| Nov 23 | Ground K in CAL FIRE's 2026-27 budget: 356 engines statewide, 42 surge engines. K = engines moved in from other units (option A). Grounded K = 8 to 12. | Team lead's decision. The surge engines are the published match to K: extra engines staffed on dangerous days. |
| Nov 23 | Baseline K = 8 (grounded, station share). K = 20 and 40 reported as upside from a larger future budget. | Team lead's decision. The baseline reflects today's budget; the upside shows the value of more engines. |
| Nov 23 | Main plan weight: `1 + log(1 + homes within 10 km)`. The handoff weight `1 + homes` becomes a sensitivity. | Team lead's decision. At K = 8 the stage 2 forecast reaches 677 of 741 fires against 668 with the homes weight, and the homes-weighted share barely moves. |
| Nov 24 | Gate A: the team writes its own wording of the main finding. The measured context is kept in this file. | Team decision. The original wording still holds in size, but the daily gain is now measurable (+9 fires at K = 8). |
| Nov 24 | Gate B: the main run uses the stage 2 features. | Team decision. Higher ROC AUC (0.828 against 0.819) and good staging results (+9 over the map at K = 8, interval above zero). |
| Nov 24 | Gate C: present LightGBM. | Team decision. It forecasts best. It is harder to explain than logistic regression. |
| Nov 24 | Gate D: escape weighting and backup coverage for busy stations stay out of the model. Both are reported as findings. | Team decision. Experiments 03 and 04 showed no gain. |
| Nov 24 | Gate E: report one unit. | Team decision. A duty chief stages engines for one unit, so this matches the real decision. The unit is TCU (row below). |
| Nov 24 | Gate F: do not build the what-if agent. | Team decision. |
| Nov 24 | Stage 3 stages one shared statewide fleet and reports each unit's share of the result. | Team lead's decision. The statewide run should cover all units. Splitting the 42 surge engines by unit leaves about 2 per unit. |
| Nov 24 | Stage 3 fleet size: K = 42, all of CAL FIRE's surge engines. | Team lead's decision. It applies the pilot's budget grounding to the whole state. |
| Nov 24 | The pilot still reports one unit (gate E stands): Tuolumne-Calaveras (TCU). Stage 3 reports every unit. | Team lead's decision. |
| Nov 24 | Stage 3 trains LightGBM on all fire rows plus 10% of no-fire rows, on the laptop. A cloud run on every row is a later final check, to bring to the team after the stage 3 result. | Team lead's decision. Experiment 05: the forecast keeps its skill at 10%; staging moves by −3 to +1 fires at K = 8. Step 09 needs 8 to 10 GB statewide on every row. |
| Nov 25 | Step 09 statewide goes ahead without the 1,215 missing neighbor tiles. If lightning passes the keep-or-drop rule, download them to fill the edge gap, then rerun. | Team lead's decision. The columns already separate lightning fires from other fires (29.7% against 1.7%). The download would delay stage 3 by a day before the Dec 4 slides. |
| Nov 25 | Lightning feature design approved, with its keep-or-drop rule, before any result: four columns (step 08b), measured statewide as stage 2 with and without lightning. Keep lightning in the main run only if ROC AUC rises with a 95% interval above 0 and fires within reach at K = 42 do not fall. | Team lead's decision. See "Lightning features for stage 3" below. |
| Nov 26 | Run stage 3 on every row in the cloud now (steps 09, 11 and 12, run name `statewide_recorded_stage2_full`), without first bringing the 10% result to the team. GitHub Codespaces, 4 cores and 16 GB. | Team lead's decision. The 10% result is strong, and the team is away for Thanksgiving. GitHub offers this repo no machine larger than 4 cores and 16 GB. See "Cloud run" below. |
| Dec 8 | Recommend one plan per summer, built in spring by the LightGBM model with typical weather (step 13). Report the result as a range, 2,192 to 2,219 fires, from the two definitions of typical weather fixed before the run. The same-summer plan (2,215) is reported as a hindsight benchmark. Update the report and add step 13 to the repository. | Team decision. The deck's seasonal plan sums the same summer's forecasts, which use the previous day's weather, so it can only be built after the summer. The spring plan uses only what is known before June 1 and keeps LightGBM in the recommendation. |

Decisions from the handoff that still stand: a separate set of candidate staging sites, and all baselines through the same optimizer. The handoff's plan weight (`1 + homes`) and fleet sizes (K = 5, 10, 20, 40) were replaced on Nov 23 (rows above).

## Current status

| Phase | Status | Result |
|---|---|---|
| 0. Setup | Done | Environment, folders, private GitHub repository. |
| 1. Data | Done | 164 files, 23.85 GB. The first 162 passed a full recheck of size, checksum and content. |
| 2. Labels | Done | 43,114 fire events statewide. Validated against wildfire records for 2012 to 2020. |
| 3. Features | Pilot version done | 1,764,364 rows for the pilot region, with both labels. |
| 4. Model | Pilot version done, option 1A | Five forecasts on the recorded label. LightGBM ROC AUC 0.819 on 2019 to 2020. |
| 5. Coverage | Pilot version done | 305 candidate sites, 171 stations, road drive times to 1,033 cells. |
| 6. Optimization | Pilot version done | Maximal covering model, solved exactly. |
| 7. Backtest | Stage 2 done (Nov 23) | 244 test days (2019 to 2020), 7 policies, baseline K = 8 with K = 5 to 40, plan weight 1 + log(1 + homes). At K = 8 the stage 2 forecast reaches 677 of 741 fires, 9 more than a fixed plan (+3 to +15). |
| Stage 3. Statewide | Done (Nov 27) | On the laptop, steps 07 to 12 statewide. Main run: stage 2 LightGBM on 10% of no-fire rows, one shared fleet of K = 42. Lightning tested and dropped by the pre-set rule. The cloud run on every row confirms it. See "Stage 3 result" and "Cloud run" below. |
| 8. Slides | Done (Dec 4) | Presented Dec 7. The slides use the same-summer seasonal plan (2,215), which needs hindsight. |
| Seasonal plans (step 13) | Done (Dec 8) | Spring LightGBM plan: 2,192 to 2,219 fires, against 2,212 for daily plans. See "Seasonal plans and the spring plan (Dec 8)". |
| 9. Report | In review | Due Dec 9. Version 2 adds the spring plan as the recommendation. |

### Pipeline steps in the repository

| Step | Script | Output |
|---|---|---|
| 01 | `src/01_download.py` | All raw data and a manifest with checksums. |
| 01b | `src/01b_download_lightning.py` | Stage 3. Daily lightning flash counts for the 1,884 statewide study tiles, 2012 to 2020. Resumable. |
| 02 | `src/02_build_grid.py` | 24,842 grid cells of 4 km, with jurisdiction shares, CAL FIRE unit and the pilot flag. |
| 03 | `src/03_build_ignitions.py` | 43,114 fire events from 996,493 satellite detections in California. |
| 04 | `src/04_flag_land_cover.py` | Cropland flag: 7,890 events. |
| 05 | `src/05_validate_labels.py` | Label validation against 72,994 recorded wildfires. |
| 06 | `src/06_define_labels.py` | Prescribed-burn flag (979 events), main labels, autumn holdout, label counts per unit. |
| 07 | `src/07_extract_roads.py` | Drivable roads in the region plus a 30 km margin. Pilot: 1,086,076 road pieces. Statewide (Nov 24): 3,282,548 road pieces, 869,774 km, peak memory 1.4 GB. |
| 07b | `src/07b_extract_recreation.py` | Recreation places (campgrounds, picnic and fire sites, trailheads, boat launches) in the region plus a 30 km margin. Pilot: 4,946. Statewide (Nov 24): 14,275. |
| 08 | `src/08_build_features.py` | The feature table, with the recorded-wildfire and satellite labels. Pilot: 1,764,364 rows (2012 to 2025). Statewide (Nov 24): 7,221 cells, 7,928,658 rows (2012 to 2020), 14,901 rows with a recorded wildfire, no missing values. |
| 09 (stage 3) | `src/09_train_model.py ... statewide` | Region argument, 10% no-fire sample with weight 10, `stage2_lightning` feature set, scoring in chunks. The pilot stage 2 rerun reproduces every output exactly. Statewide stage 2 and stage 2 with lightning ran on Nov 25 (about 1 hour each, peak 5.7 GB). |
| 08b | `src/08b_add_lightning.py` | Stage 3. Four lightning columns per row, in their own file in the feature table's row order. Statewide (Nov 25): 7,928,658 rows; 4,000 rows recomputed a second way match exactly. |
| 09 | `src/09_train_model.py` | Five forecasts, their test scores with confidence intervals, calibration, feature importance, and the predictions for the staging step. Takes the label as an argument: `recorded` (default) or `satellite`. |
| 10 | `src/10_build_coverage.py` | Road network, candidate staging sites, fire stations, drive times, fixed coverage. Statewide (Nov 24): 2,021 candidate sites, 822 stations; stations reach 45.6% of the 7,221 study cells within 20 minutes (pilot: 61.4%). |
| 11 | `src/11_stage_and_backtest.py` | The staging model, one decision day, and the replay of the test years for seven policies. Takes the same arguments as step 09. Statewide (Nov 26): one shared fleet, K = 21, 42 and 84, and a by-unit table. The pilot rerun reproduces every output exactly. About 20 minutes per statewide run, peak 1.9 GB. |
| 12 | `src/12_compare_runs.py` | Paired comparison of two runs. Since Nov 25: region from the run names, 95% intervals, and a lightning-caused-fire subset. The pilot rerun reproduces every old row exactly. |
| 12 | `src/12_compare_runs.py` | Compares two runs on the same test days, overall and on holiday days, with paired intervals. |
| 13 | `src/13_seasonal_plans.py` | Main run only (Dec 8). Nine policies from stations only to perfect foresight, including the spring LightGBM plan. Reproduces step 11's daily, perfect, stations-only and map results, and checks that the saved model reproduces step 09's forecasts. |
| Experiment | `src/experiments/exp01_recorded_label.py` | Not a pipeline step. Tested official wildfire records as the label before the Nov 18 decision. |
| Experiment | `src/experiments/exp02_lightning_check.py` | Not a pipeline step. Tests whether public lightning tile counts line up with lightning-caused fires. |
| Experiment | `src/experiments/exp03_escape_weighting.py` | Not a pipeline step. Tests plans that aim at fires likely to grow past 10 acres, on fixed plans over 2012 to 2020. Negative. |
| Experiment | `src/experiments/exp04_busy_stations.py` | Not a pipeline step. Measures how often the nearest station is busy with an earlier fire when a new fire starts. About 1%. |
| Experiment | `src/experiments/exp05_negative_sampling.py` | Not a pipeline step. Tests training LightGBM on all fire rows plus 10% or 2% of no-fire rows, so stage 3 fits on the laptop. Forecast unchanged; staging within 3 fires. |

Outputs of steps 09 and 11 are named `<region>_<label>`: `pilot_recorded` is the main run, `pilot_satellite` the comparison run.

Every script starts with a plain-language header. Every number in this file comes from a script's printed output or a table in `outputs/tables/`.

### The pilot feature table

| Measure | Value |
|---|---|
| Cells (SRA-majority, in the four units) | 1,033 |
| Days (June 1 to September 30, 2012 to 2025) | 1,708 |
| Rows | 1,764,364 |
| Columns | 37 |
| Missing values | 0 |
| Rows with a recorded wildfire, 2012 to 2020 | 4,326 of 1,134,234 (1 in 262) |
| Recorded-wildfire rows: train 2012 to 2017 / validation 2018 / test 2019 to 2020 | 3,081 / 520 / 725 |
| Rows with a satellite fire event, 2012 to 2025 | 369, or 1 in 4,781 |
| Satellite rows: train 2012 to 2022 / validation 2023 / test 2024 to 2025 | 287 / 23 / 59 |

The recorded-wildfire columns are empty after 2020, because the record ends there.

Feature groups: prior-day weather (10 gridMET variables), fuel shares (9 groups), housing units in the cell and within 10 km, population, distance to the nearest road and major road, road length in the cell, SRA share, and calendar columns.

A first plain comparison, with no model, shows the expected direction. Days with a fire event had a hotter and drier prior day (maximum temperature 33.1 C against 32.0 C). Cells with a fire event have more homes and more roads. The differences are small: about 0.2 standard deviations at most.

### Option 1A: the model on recorded wildfires (Nov 18)

Step 09 (`recorded`) trained five forecasts on 2012 to 2017, chose settings on 2018, and scored them once on 2019 to 2020 (725 fire rows, 741 fires).

| Forecast | ROC AUC (0.5 = random) | Fires in the top 10% of cells each day (10% = random) | 90% interval |
|---|---|---|---|
| Base rate | 0.500 | 12.0% | 10.2% to 14.1% |
| Fire danger only | 0.527 | 11.0% | 9.0% to 13.4% |
| Historical map | 0.754 | 40.8% | 37.7% to 43.8% |
| Logistic regression | 0.820 | 50.2% | 47.0% to 53.3% |
| LightGBM | 0.819 | 50.3% | 47.0% to 53.5% |

- **Both full models beat the historical map.** LightGBM catches 9.5 more points of fires in the top 10% (90% interval 6.8 to 12.0), in 100% of resamples.
- **No overfitting.** LightGBM scores 0.800 on its training years and 0.819 on the test years.
- **Logistic regression matches LightGBM.** It has the better average precision (0.023 against 0.017).
- **Fire danger alone still has no skill** (0.527).
- **Place dominates.** Cell traits give 83% of LightGBM's gain, weather 11% and calendar 6%. Population alone gives 32%.
- **The probabilities are too high for the test years.** The model predicts 1.42 times the fires that 2019 and 2020 had, because those years had fewer fires than the training years. It was right on 2018 (0.995). This does not change the plans (see the limitations document).

Sources: `model_metrics_pilot_recorded.csv`, `model_lift_pilot_recorded.csv`, `model_feature_importance_pilot_recorded.csv`.

### Option 1A: staging and backtest (Nov 18)

Recorded wildfires within 20 minutes of a station or a staged engine, 2019 to 2020, of 741:

| Policy | K = 5 | K = 10 | K = 20 | K = 40 |
|---|---|---|---|---|
| Stations only | 656 | 656 | 656 | 656 |
| Uniform (homes only, same plan every day) | 660 | 667 | 679 | 701 |
| Historical map (same plan every day) | 660 | 672 | 679 | 703 |
| Fire danger only | 660 | 667 | 679 | 701 |
| Logistic regression | 669 | 671 | 683 | 703 |
| LightGBM | 667 | 671 | 684 | 703 |
| Perfect foresight | 724 | 724 | 724 | 724 |

- **Staging helps.** Ten engines add 11 to 16 fires over the stations alone. Forty engines add 47.
- **The forecast adds little over a fixed plan.** LightGBM against the historical map: +7 at K = 5 (better in 99.8% of resamples), -1 at K = 10, +5 at K = 20 (93%), 0 at K = 40. Logistic regression gives +9 at K = 5.
- **Plans without the homes weight favor the forecast a little more.** At K = 10, logistic regression reaches 682 and the historical map 670.
- **The ceiling is far above every policy.** Perfect foresight reaches 724 with any fleet size. The gap is 52 fires at K = 10.
- **Large fires.** Of the 55 recorded wildfires that reached 10 acres, stations reach 49. With 10 engines, LightGBM reaches 51 and the historical map 49.
- **Satellite fire events (fires that grew large enough to see).** Of 58, stations reach 40. With 10 engines, the homes-only plan reaches 47, the historical map 45 and LightGBM 46. A forecast trained on recorded wildfires does not aim engines at the fires that grow. The numbers are small.

**The decision day** (fixed rule: the test day with the most fire events) is 2020-07-12, with 9 recorded wildfires. Stations reach 8. No plan reaches the ninth.

Sources: `backtest_pilot_recorded.csv`, `backtest_vs_map_pilot_recorded.csv`, `staging_day_pilot_recorded.csv`.

### Holidays (option 1C, part) (Nov 18)

Step 08 added three flags: July 4, July 3 to 5, and the Saturday to Monday of Labor Day weekend. Step 09 (`recorded holidays`) trained the same five models with them. Step 12 compared that run with the main run on the same test days.

**In the training data, July 4 stands out and Labor Day does not.** Pilot region, 2012 to 2020, recorded wildfires per 1,000 cell-days:

| Days | With the flag | Other days |
|---|---|---|
| July 4 | 6.02 | 3.92 |
| July 3 to 5 | 5.06 | 3.91 |
| Labor Day weekend | 3.12 | 3.96 |

**The models gain nothing from the flags.** Test years 2019 to 2020:

| Measure | Without holidays | With holidays | Difference (90% interval) |
|---|---|---|---|
| LightGBM ROC AUC, all test days | 0.8191 | 0.8203 | +0.0012 (+0.0004 to +0.0021) |
| LightGBM fires in the top 10% of cells each day | 50.3% | 50.9% | +0.6 points (0.0 to +1.2) |
| Logistic fires in the top 10% of cells each day | 50.2% | 50.2% | 0 |
| Fires in the top 10% of cells each day, holiday days only (34 fires), both models | 50.0% | 50.0% | 0 |
| Backtest, any policy and fleet size | | | 0, except +2 fires for LightGBM at K = 5 |

- **LightGBM never splits on the holiday flags.** They get 0.0% of its gain. Its small gains come from a side effect: with three more columns, the random choice of columns for each tree changes. They are not caused by the holidays.
- **Logistic regression gives the flags small weights.** On holiday days it raises the expected fires from 49 to 53, but 34 happened. That moves away from the truth.
- **A holiday flag cannot change where engines go.** It has the same value in every cell on a day, so it can only move all cells up or down together. To change the plan, the model would need to learn that holidays raise risk more in some places than in others. It did not, with 141 July 3 to 5 fires over 9 years.
- **The test years had no holiday spike.** On the 12 test holiday days, the fire rate was 2.7 per 1,000 cell-days, against 2.9 on all test days.

Decision for the main run: keep the base features. The holiday run stays in the repository as `pilot_recorded_holidays`. It is a valid negative result for the report.

Holidays may still matter in two ways we did not test:

- **Statewide.** July 4 has 2.3 times the fires of an average day across SRA-majority cells, against 1.5 times in the pilot.
- **Fleet size per day.** A holiday says which days are risky, not which places. It could support a decision on how many engines to stage on a given day. The staging model holds the fleet size fixed.

Sources: `compare_pilot_recorded_holidays_vs_pilot_recorded.csv`, `compare_backtest_pilot_recorded_holidays_vs_pilot_recorded.csv`, `model_feature_importance_pilot_recorded_holidays.csv`.

### Recreation places (Nov 18)

The team asked whether campfires and fireworks near recreation sites explain holiday fires. Step 07b took 4,946 recreation places in the pilot rectangle from the OpenStreetMap file:

| Category | OpenStreetMap tags | Places |
|---|---|---|
| Campgrounds | tourism=camp_site, tourism=caravan_site | 1,258 |
| Picnic and fire sites | tourism=picnic_site, amenity=bbq, leisure=firepit | 2,906 |
| Trailheads | highway=trailhead | 352 |
| Boat launches | leisure=slipway | 430 |

Step 08 turned them into counts within 10 km of each cell and the distance to the nearest campground. It also added "holiday x place" columns, which are zero on normal days. They let even a linear model learn that a holiday raises the risk more near campgrounds (campfires) or near homes (fireworks).

**A plain look at the data first, with no model (2012 to 2020).** It finds no campground effect on holidays:

- Holidays have 1.0 to 1.2 times the fires of other days in cells with 0 to 5 campgrounds nearby, and 0.8 times in cells with 6 or more.
- July 3 to 5 has 1.8 times the usual fires in the least populated third of cells and 1.1 times in the most populated third. These rest on 18 and 86 fires.

(One-off check, not in a committed table.)

**Model results, test years 2019 to 2020.** Each run is compared with the main run on the same days (step 12):

| Run | Model | ROC AUC | Fires in the top 10% of cells each day | Better than the main run in |
|---|---|---|---|---|
| Main run | Logistic | 0.8203 | 50.2% | |
| + recreation | Logistic | 0.8221 | 51.7% (+1.5, interval +0.2 to +2.9) | 96% of resamples |
| + recreation + holidays | Logistic | 0.8226 | 51.6% (+1.4, interval 0.0 to +2.8) | 93% |
| Main run | LightGBM | 0.8191 | 50.3% | |
| + recreation | LightGBM | 0.8215 | 50.5% (+0.1) | 55% |
| + recreation + holidays | LightGBM | 0.8210 | 49.5% (-0.8) | 13% |

- **Recreation places help the ranking a little.** The gain is clear for logistic regression and close to zero for LightGBM. In LightGBM they get 2.6% of the gain. The distance to the nearest campground is the most used.
- **Holiday-by-place columns add nothing.** LightGBM gives them 0.1% of its gain. Logistic regression gives the campground column a weight near zero. On the 12 test holiday days, logistic regression gets slightly worse: it catches one fewer of 34 fires and expects 53 fires where 34 happened.
- **No staging result changes.** Every policy and fleet size stays within one fire of the main run.

**What we conclude:** recreation places are a small, real improvement to the forecast. The data does not show more holiday fires near campgrounds in this region. Staging does not change, because the plan already covers the places these features point to.

**Proposal (not decided):** keep the main run as it is for now. Carry the recreation features into stage 2 with the lags, because they cost nothing and help the ranking a little. Leave the holiday columns out.

Sources: `compare_pilot_recorded_recreation_vs_pilot_recorded.csv`, `compare_pilot_recorded_recreation_holidays_vs_pilot_recorded.csv`, the matching `compare_backtest_...` tables, `model_feature_importance_pilot_recorded_recreation.csv`, `recreation_by_category_pilot.csv`.

### Lightning check (Nov 18)

**The data.** NOAA's Severe Weather Data Inventory publishes daily counts of cloud-to-ground lightning flashes for each 0.1-degree tile (about 11 km by 9 km). The counts come from the Vaisala National Lightning Detection Network. They cover 2012 onward and are free, with no login. The single strikes are open only to NOAA staff. GOES satellite lightning is also free, but it starts in 2017, too late for the training years.

**Download size.** One request returns one tile for up to one year and takes about 3.5 seconds.

| Area | Tiles | Requests for 2012 to 2020 | Time |
|---|---|---|---|
| Pilot study cells | 264 | 2,376 | about 2.3 hours |
| Statewide SRA-majority cells | 1,884 | 16,956 | about 16.5 hours |

**Is it accurate?** `src/experiments/exp02_lightning_check.py` took the 230 lightning-caused (natural) recorded wildfires in the pilot and 230 human-caused ones at random. It looked for lightning in each fire's tile from 7 days before discovery to the day after.

| Fires | With lightning in their tile | Median flashes, when any |
|---|---|---|
| Natural cause | 193 of 230 (83.9%) | 9 |
| Human cause | 16 of 230 (7.0%) | 1 |

The data separates the two kinds of fire well.

**What a morning forecast could know.** The duty chief decides in the morning, so the forecast can only use lightning up to the day before. Most lightning fires are found the same day as the strike. Only 27.0% of natural-cause fires had lightning in their tile on the 7 days before the discovery day, against 5.2% of human-cause fires.

**How much this could matter.**

| | Pilot | Statewide, SRA-majority cells |
|---|---|---|
| Share of summer fires with a natural cause | 5.2% (230 of 4,464) | 9.0% (1,394 of 15,518) |
| Share of fires of 300 acres or more with a natural cause | 4% (2 of 48) | 13% (33 of 254) |
| Share of acres burned by natural-cause fires | 13% | 24% |

In the pilot, prior-day lightning could flag about 62 fires over 9 years. That is roughly 1.4% of all fires and about 3 fires in the test years. That is too few to measure or to change a plan.

Lightning fires do start farther from stations. In 2019 and 2020, 8 of 20 natural-cause fires (40%) started outside station reach, against 12% of human-caused fires. Per fire, staging matters more for them. The numbers are small.

**One caution for any later use.** The service reports days in UTC. Fire discovery dates are local. An evening strike in California falls on the next UTC day. A pipeline step would have to align the two.

**Recommendation:** do not add lightning to the pilot. Reconsider it for the statewide run, where lightning causes 13% of the large fires and 24% of the burned acres. The download would run unattended for about 16.5 hours. A second possible use is outside the current model: restaging during the day after a storm passes, instead of only in the morning.

Sources: `experiment_lightning_summary_pilot.csv`, `experiment_lightning_check_pilot.csv`. The tile and request counts, the shares by cause, and the 27.0% figure come from one-off checks on 2026-11-18 and are not in committed tables.

### Stage 2 forecast (Nov 23)

Feature set `stage2` = base + recreation + 11 new columns: 3-day and 7-day means of ERC, VPD, maximum temperature and wind, days since 2.5 mm of rain, and recorded summer wildfires per season in the cell and within 10 km over the 10 seasons before the row's year (FPA FOD 1992 to 2020, never the row's own year). Run: `09_train_model.py recorded stage2`. Comparison: `12_compare_runs.py pilot_recorded pilot_recorded_stage2`.

| Test 2019 to 2020 (725 fire rows) | Base | Stage 2 | Difference (90% interval) |
|---|---|---|---|
| LightGBM ROC AUC | 0.819 | 0.828 | +0.009 (+0.005 to +0.012) |
| LightGBM fires in the top 10% of cells each day | 50.3% | 49.5% | −0.8 points (−2.4 to +0.8) |
| Logistic ROC AUC | 0.820 | 0.828 | +0.007 (+0.003 to +0.012) |
| Logistic fires in the top 10% of cells each day | 50.2% | 47.3% | −2.9 points (−5.0 to −1.0) |

- The ranking improves overall but not at the top. Stage 2 holds more fires in the top 30% of cells (LightGBM 79.7% against 77.7%) and about the same in the top 5% and top 20%.
- The past fire rate takes 52% of LightGBM's gain. Population and roads drop accordingly. The recent-weather columns take 2.9%. All weather together is under 9%.
- So the new signal is again mostly about place. The forecast still beats the historical map clearly (LightGBM +8.7 points in the top 10%).
- The base run was rerun on the rebuilt feature table and reproduces exactly.

### Stage 2 backtest (Nov 23)

Run: `11_stage_and_backtest.py recorded stage2`. Fires that started within 20 minutes of a station or a staged engine, of 741 (plans with the old weight, 1 + homes; see "Main plan weight switched" below for the current numbers; 90% interval of the difference from the historical map, paired by day):

| K | Historical map | Logistic | LightGBM | LightGBM gain over map | Perfect foresight |
|---|---|---|---|---|---|
| 5 | 660 | 668 | 668 | +8 (+3 to +13) | 724 |
| 10 | 672 | 670 | 671 | −1 (−6 to +4) | 724 |
| 20 | 679 | 690 | 688 | +9 (+3 to +15) | 724 |
| 40 | 703 | 702 | 702 | −1 (−3 to 0) | 724 |

Stations alone reach 656.

- Stage 2 against base: the backtest moves by −1 to +7 fires. The forecast gain did not change the staging result.
- LightGBM and logistic regression tie in staging (within 2 fires at every K), even though LightGBM is 2.2 points ahead on the stage 2 forecast.
- The best gain over a fixed seasonal plan is 11 fires of 741 (1.5%). Perfect foresight would gain 21 to 64. Daily forecasts capture at most a fifth of what daily restaging could achieve.
- With the 1 + log(1 + homes) weight, the stage 2 forecasts reach 679 of 741 at K = 10 (base forecasts: 676 to 680). The weight matters about as much as the forecast.
- The main finding holds after stage 2: in summer, where engines wait matters more than which day they move.

### Fleet size grounded in CAL FIRE's budget (Nov 23)

K had been a set of test values (5, 10, 20, 40). Step 10b (`src/10b_ground_fleet_size.py`) now ties it to the Governor's Budget Summary 2026-27 (`docs/CA_StateBudget26-27_CALFIREENGINES.pdf`, pages 51 to 53): 356 CAL FIRE engines, plus 42 surge engines "staffed during periods of elevated fire weather". Option A (team lead's choice): K = engines moved into the region from other units, so no station in the region loses coverage. That is what step 11 already assumes.

| Basis for the region's share | Share | Engines in the four units (of 356) | Surge engines for the region (of 42) |
|---|---|---|---|
| Active state fire stations (preferred) | 19.7% | 70 | 8 |
| SRA land area | 14.2% | 51 | 6 |
| Summer wildfires in SRA cells | 28.8% | 102 | 12 |
| Population (shown as a warning only) | 10.8% | 38 | 5 |

Grounded K = 8 to 12, which brackets the main test value of 10. The other units hold about 286 engines, so K = 10 is about 3.5% of them. Step 11 now also runs K = 8 and 12.

Fires within 20 minutes of 741 at the grounded K (old weight, 1 + homes; difference from the fixed map plan, 90% interval, paired by day):

| K | Map | Logistic, base | LightGBM, base | LightGBM, stage 2 | LightGBM stage 2 gain over map |
|---|---|---|---|---|---|
| 8 | 665 | 670 | 670 | 668 | +3 (−3 to +9) |
| 10 | 672 | 671 | 671 | 671 | −1 (−6 to +4) |
| 12 | 673 | 674 | 672 | 672 | −1 (−6 to +3) |

- At a realistic fleet size, no forecast plan beats the fixed seasonal plan by a margin we can tell from chance. Every interval spans 0.
- This strengthens the main finding: daily restaging pays off only at fleet sizes the budget does not support for this region (K = 20), and even there by 9 to 11 fires.
- Limits: assumes engines are spread like stations and all 356 are staffed in summer. The budget does not say whether the 42 surge engines are inside the 356.

### Baseline K = 8 and the upside of a larger fleet (Nov 23)

Team lead's decision: the grounded K is the baseline, and larger fleets show what a bigger future budget could buy. Step 11 now uses K = 8 (station-based share of the 42 surge engines) as the baseline for the decision day and all sensitivity runs. K = 12 is the grounded upper value. K = 20 and 40 are upside. The main backtest rows did not change. Only runs that use the baseline moved from K = 10 to K = 8.

Upside over the baseline, stage 2 LightGBM, 20 minutes (old weight, 1 + homes; the current table is under "Main plan weight switched"; two test seasons; 90% interval paired by day). Cost is a rough upper bound: $32.6 million for 13 year-round engines (budget page 52), so about $2.5 million per engine per year.

| K | Extra engines | Fires reached (of 741) | Extra fires (90% interval) | Extra fires per season | Rough cost per year |
|---|---|---|---|---|---|
| 8 (baseline) | 0 | 668 | | | |
| 12 (grounded upper) | 4 | 672 | +4 (+1 to +8) | 2 | $10 million |
| 20 (upside) | 12 | 688 | +20 (+13 to +28) | 10 | $30 million |
| 40 (upside) | 32 | 702 | +34 (+24 to +44) | 17 | $80 million |

- More engines reach clearly more fires. Moving from 8 to 20 engines adds 20 fires, five to seven times the forecast's gain over the fixed plan at K = 8 (+3).
- Returns fall with size: about 1.7 extra fires per engine up to 20 engines, then about 0.7 per engine from 20 to 40.
- A larger fleet helps the fixed plan almost as much (map: +14 at K = 20, +38 at K = 40). The fleet size matters more than how the engines are chosen each day.
- At K = 8, the softer weight 1 + log(1 + homes) reaches 677 against 668 with the homes weight.

### Plan weight: homes against log of homes (Nov 23)

The team asked whether a weight of log(1 + homes within 10 km) catches more fires than 1 + homes. Step 11 now runs `w = 1 + log(1 + homes)` as a sensitivity (the leading 1 keeps cells with no homes nearby in play). Base forecasts, K = 10, 20 minutes, fires within reach of 741:

| Plan weight | Historical map | Logistic | LightGBM | Homes-weighted share (LightGBM) |
|---|---|---|---|---|
| 1 + homes (main) | 672 | 671 | 671 | 98.2% |
| 1 + log(1 + homes) | 669 | 680 | 676 | 98.1% |
| none | 670 | 682 | 681 | 98.0% |

- A softer weight lets the forecast decide more of the plan. Forecast plans then reach 5 to 9 more fires, and beat the map by 7 to 11.
- The homes-weighted share barely moves, so the softer weight gives up almost nothing on protecting homes.
- The gain is about 1% of fires. The paired intervals against the map are not yet computed for this setting.

### Main plan weight switched to log of homes (Nov 23)

Team lead's decision: step 11 now builds every plan with `w = 1 + log(1 + homes within 10 km)` (`PLAN_WEIGHT = "log_homes"`). The old weight, `1 + homes`, and no weight are the sensitivities. The homes-weighted share still weights fires by `1 + homes`, so that outcome measure is unchanged. All six backtests were rerun. Both weights reproduce their earlier numbers exactly.

Stage 2, 20 minutes, fires within reach of 741 (90% interval of the difference from the map, paired by day):

| K | Historical map | Logistic | LightGBM | LightGBM gain over map | Perfect foresight |
|---|---|---|---|---|---|
| 5 | 666 | 667 | 668 | +2 (−4 to +8) | 724 |
| 8 (baseline) | 668 | 677 | 677 | +9 (+3 to +15) | 724 |
| 10 | 669 | 679 | 679 | +10 (+5 to +16) | 724 |
| 12 (grounded upper) | 670 | 679 | 681 | +11 (+5 to +18) | 724 |
| 20 (upside) | 679 | 695 | 693 | +14 (+6 to +22) | 724 |
| 40 (upside) | 705 | 713 | 711 | +6 (+2 to +11) | 724 |

Stations alone reach 656.

- **The forecast now beats the fixed plan at the baseline K.** At K = 8 to 20 every LightGBM interval is above 0. Under the old weight, every interval at K = 8 to 12 spanned 0. The log weight let the forecast, not the homes count, decide where the engines go.
- **The gain is still small.** +9 fires of 741 is 1.2%. Perfect foresight would reach 56 more than the map at K = 8, so the forecast captures about a sixth of what daily restaging could achieve.
- Base forecasts at K = 8: LightGBM +7 (−1 to +15), logistic +8 (0 to +16). Stage 2 makes the gain clearer.
- LightGBM and logistic still tie in staging (within 2 fires at every K).
- **The main finding needs a softer wording.** "Where engines wait matters more than which day they move" still holds in size: stations reach 656, and the daily forecast adds 9. But daily moves now add a measurable gain. The team should confirm the wording.

Upside over the baseline, stage 2 LightGBM (`outputs/tables/backtest_upside_pilot_recorded_stage2.csv`; cost as above, a rough upper bound):

| K | Extra engines | Fires reached (of 741) | Extra fires (90% interval) | Extra fires per season | Rough cost per year |
|---|---|---|---|---|---|
| 8 (baseline) | 0 | 677 | | | |
| 12 (grounded upper) | 4 | 681 | +4 (+1 to +8) | 2 | $10 million |
| 20 (upside) | 12 | 693 | +16 (+10 to +23) | 8 | $30 million |
| 40 (upside) | 32 | 711 | +34 (+24 to +44) | 17 | $80 million |

- Returns fall with size: about 1.3 extra fires per engine up to 20 engines, then 0.9 per engine from 20 to 40.
- The fixed map plan gains +11 at K = 20 and +37 at K = 40. Fleet size is still the biggest lever.

### Escape weighting experiment (Nov 23)

Question: should plans value each cell by the chance that a fire there grows to 10 acres or more? Experiment `src/experiments/exp03_escape_weighting.py`; it changes no pipeline file. The test years hold only 6 large fires outside station reach, so the experiment scores fixed seasonal plans over nine seasons, 2012 to 2020. All plan inputs come from 1992 to 2011 only, and the trained forecasts are not used. Settings were fixed before the run. Two plans, with the same optimizer and plan weight as step 11:

- `fire_map`: the past fire rate near the cell (step 09's formula, rebuilt on 1992 to 2011).
- `escape_map`: the fire rate times the share of nearby past fires that reached 10 acres (expected large fires).

History check: the large-fire share is stable across the history decades (9.6% in 1992 to 2001, 9.0% in 2002 to 2011), so older records do not distort it much. It is lower in 2012 to 2020 (7.3%).

Ranking, 2012 to 2020, share of fires in each map's top 10% of cells:

| Map | All fires | 10+ acres | 100+ acres |
|---|---|---|---|
| fire_map | 31.5% | 16.3% | 10.2% |
| escape_map | 15.0% | 22.1% | 19.3% |

Backtest, 2012 to 2020, 20 minutes, fires within reach (escape_map minus fire_map, 90% interval paired by day). Stations alone reach 3,744 of 4,464 fires and 241 of 326 large fires:

| K | All fires (of 4,464) | 10+ acres (of 326) | 100+ acres (of 88) |
|---|---|---|---|
| 5 | +9 (−4 to +23) | 0 (−6 to +6) | 0 (−4 to +3) |
| 8 (baseline) | −30 (−42 to −17) | +1 (−2 to +4) | +1 (0 to +3) |
| 12 | −53 (−68 to −38) | −2 (−6 to +2) | −1 (−4 to +2) |
| 20 | −56 (−75 to −38) | +4 (−1 to +9) | +1 (0 to +3) |
| 40 | −110 (−134 to −88) | +2 (−2 to +6) | +1 (0 to +3) |

- **The escape signal is real, but staging cannot use it.** The escape map finds where large fires start (22% of them in its top 10% of cells, against 16%). The plans built from it reach no more large fires at any K. Every interval spans 0.
- **It costs fires overall.** At K = 8 the escape plan reaches 30 fewer fires (−42 to −17), and the loss grows with K.
- Likely reason: 74% of large fires already start within station reach. The rest are in remote cells that few staging sites reach within 20 minutes.
- **Recommendation: do not add escape weighting to step 11.** Report it as a negative finding. It supports the main finding: the stations already cover most fires that grow.
- Limit: a fire's final size depends partly on how fast engines reached it, so the escape share mixes the land with the past response.

### Busy stations experiment (Nov 23)

Question: the staging model treats every station and engine as free all day. How often is the station that would answer a fire still busy with an earlier fire? Experiment `src/experiments/exp04_busy_stations.py`; it changes no pipeline file. Same 4,464 fires as experiment 03 (2012 to 2020). Each fire is answered by one engine from its first-due station (the station with the shortest drive). That station is busy until containment, or for a fixed 2 or 4 hours.

- Fires start almost every day in the region (5 or more on 37% of season days), but at different places.
- Most fires end fast: median 0.7 hours from discovery to containment, 90% within 4.1 hours. The containment time is missing for 35% of fires.
- Of fires within station reach, the median fire is reached by two stations; 28% by only one.

| Station busy until | First-due station busy (of 3,726) | No free station within 20 min | Per season | Of those, 10+ acres | 2019 to 2020 test years (of 638) |
|---|---|---|---|---|---|
| Containment (cap 24 h) | 106 (2.8%) | 37 (1.0%) | 4.1 | 2 | 0 |
| Fixed 2 h | 108 (2.9%) | 41 (1.1%) | 4.6 | 3 | 0 |
| Fixed 4 h | 160 (4.3%) | 52 (1.4%) | 5.8 | 3 | 1 |

- **Busy stations are a small correction, not a lever.** About 1% of fires have no free station nearby, and almost none grow large. In the test years it is 0 to 1 fire, so the backtest counts stand.
- **Backup coverage could win back at most about 1% of fires.** That is less than the log homes weight gained. Recommendation: report it as a measured limit (limitation 15). Do not add backup coverage to the model.
- Limits: one engine per fire (CAL FIRE often sends several, so the real share is probably higher); containment is earlier than when the engine leaves.

### Stage 3 memory check and sampling experiment (Nov 24)

**Memory check.** Scaled from the pilot (estimates, not statewide runs). Statewide has 7,221 study cells: about 7.9 million rows for 2012 to 2020.

| Step | Estimated peak | Fits in 8 GB? |
|---|---|---|
| 07 roads, 07b recreation | 3 to 4 GB | Probably, but tight |
| 08 features | 4 to 6 GB for 2012 to 2020; 6 to 9 GB with 2021 to 2025 | Only if limited to 2012 to 2020 |
| 09 training | 8 to 10 GB as written | No |
| 10 drive times | 5 to 6 GB as written | Yes, with fewer sources per batch |
| 11 staging | Under 1 GB | Yes; run time unknown |

Step 09 measured 1.15 GB of arrays for the pilot's 1.13 million rows. It copies the feature table twice and turns it into 64-bit numbers for logistic regression.

**Sampling experiment.** `src/experiments/exp05_negative_sampling.py` trains stage 2 LightGBM on all fire rows plus a share of no-fire rows, each kept no-fire row weighted 1 / share. Three draws per share. The 100% model reproduces step 09's forecast and step 11's 677 fires exactly. Test years 2019 to 2020, 741 fires:

| Model | Training rows | ROC AUC | Top-10% share | Fires at K = 8 | K = 20 |
|---|---|---|---|---|---|
| 100% (step 09) | 756,156 | 0.828 | 49.5% | 677 | 693 |
| 10%, three draws | about 78,000 | 0.828 to 0.829 | 49.5% to 49.7% | 674 to 678 | 696 to 698 |
| 2%, three draws | about 18,000 | 0.826 to 0.830 | 48.6% to 50.9% | 674 to 676 | 693 to 698 |

- **The forecast does not lose skill at 10%.** ROC AUC is +0.0005 to +0.0011, and the top-10% share is within 0.1 points (every interval includes 0).
- **Staging moves by a few fires either way.** At K = 8 the 10% draws reach −3, 0 and +1 fires against the full model. At K = 20 all three reach more (+3 to +5).
- **The pre-set check** (ROC AUC within 0.005, top-10% interval includes 0, at most 2 fires apart at K = 8) passes for two of the three 10% draws. Draw 2 is 3 fires lower at K = 8 (−6 to 0).
- 2% is less stable: the top-10% share varies by 2.3 points between draws.
- Training at 10% took 6 to 7 seconds against 31 seconds for 100%.

Sources: `experiment_sampling_forecast_pilot.csv`, `experiment_sampling_staging_pilot.csv`, `experiment_sampling_vs_full_pilot.csv`. The memory figures come from a one-off scratch check on 2026-11-24 and are not in committed tables.

### Lightning features for stage 3 (Nov 25)

**The download (step 01b).** 16,956 requests, no failures, finished Nov 25 at 7:17. 185,893 flashes on 43,971 tile-days in the 1,884 tiles, 2012 to 2020.

**Data check.** Two yearly totals looked odd. Both come from real weather.

- **2020 is low (11,629 flashes).** The August siege is in the data: 4,458 flashes on August 15 to 18 (UTC), in 391 tiles on August 17. Reports give about 11,000 strikes statewide, and our tiles cover only the land around the study cells. No flashes fell in our tiles from early September to early November 2020. The same service returns September 2020 lightning for Florida and Texas, so this is not a gap in the source.
- **2015 is high (50,941 flashes).** July 2015 alone holds 22,524. Its top days (July 18 and 19) match the remnants of Hurricane Dolores. The biggest single day, October 15, 2015, matches the storms near Tehachapi that day. October is outside the training season.
- **Spot check.** 8 tile-periods requested again with shorter date ranges match the table exactly.

**Design (approved Nov 25, before any result).** Step 08b adds four columns:

| Column | What it counts |
|---|---|
| `ltg_tile_prev` | Flashes in the cell's own tile on the day before |
| `ltg_3x3_prev` | Flashes in the cell's tile and its 8 neighbors on the day before |
| `ltg_3x3_3d` | The same 9 tiles, summed over the 3 days before |
| `ltg_3x3_7d` | The same 9 tiles, summed over the 7 days before |

- "The day before" is the UTC day before. It ends at 5 pm California time, so the forecast never sees its own day. Storms after 5 pm reach the model one day late.
- The windows and the 9-tile block are fixed. They are not tuned on the test years.

**Measurement plan.** Two statewide runs on the test years 2019 and 2020. Both use stage 2 features and the same 10% no-fire sample with the same seed. The only difference is the four lightning columns. Compare ROC AUC, the top-10% share and fires within reach at K = 42, with paired intervals. Repeat the comparison on the 190 lightning-caused test fires. Rule: keep lightning in the main run only if ROC AUC rises with a 95% interval above 0 and fires within reach at K = 42 do not fall. Otherwise report it as tested.

**Step 08b results.**

- 4,000 rows (1,000 of them with lightning nearby) recomputed straight from the lightning table match exactly, for the pilot and statewide.
- Statewide, 2.4% of cell-days had lightning in the 9-tile block the day before, and 11.9% in the 7 days before.
- **The columns separate the causes (training years 2012 to 2017 only).** Lightning-caused fires had lightning in the 9-tile block the day before 29.7% of the time, against 1.7% for other fires and 2.7% for all cell-days. Over 7 days: 46.8% against 10.7% and 12.9%.
- **The edge gap is larger than the design said.** Only 3,333 of 7,221 study cells (46%) have all 9 block tiles downloaded. The average cell has 7.7 of 9. The missing neighbors are 1,215 tiles, about 14 hours more of downloading.

Sources: `lightning_check_statewide.csv`, `lightning_check_pilot.csv`. The yearly, August 2020 and spot-check figures come from one-off checks on 2026-11-25 and are not in committed tables.

**The rule applied (Nov 26): lightning fails both tests and stays out of the main run.** LightGBM, test years 2019 and 2020, statewide:

| Measure | Stage 2 | With lightning | Difference (95% interval) |
|---|---|---|---|
| ROC AUC, all 2,481 fire rows | 0.8451 | 0.8455 | +0.0003 (−0.0014 to +0.0021) |
| Fires in the top 10% of cells each day | 53.3% | 53.1% | −0.2 points (−1.0 to +0.7) |
| ROC AUC, 185 lightning-caused fire rows | 0.736 | 0.732 | −0.004 (−0.027 to +0.019) |
| Fires within reach at K = 42 (of 2,538) | 2,212 | 2,205 | −7 |

- Test 1 fails: the ROC AUC interval includes 0.
- Test 2 fails: fires within reach fall by 7.
- Even on lightning-caused fires the forecast does not improve. Lightning gets 3.1% of the model's gain, mostly taken from the weather columns.
- So the neighbor-tile download is not needed.

Sources: `compare_statewide_recorded_stage2_lightning_vs_statewide_recorded_stage2.csv`, `backtest_statewide_recorded_stage2.csv`, `backtest_statewide_recorded_stage2_lightning.csv`.

### Stage 3 result: statewide staging with one shared fleet (Nov 26)

Stage 2 LightGBM, trained on all fire rows plus 10% of no-fire rows. One shared fleet of K = 42 engines. Test years 2019 and 2020: 2,538 recorded wildfires in the 7,221 study cells, 20 minutes, road times.

| Policy | Fires within reach | Share (90% interval) | Fires of 10 acres or more (of 315) |
|---|---|---|---|
| Stations only | 1,995 | 78.6% (76.6 to 80.5) | 233 |
| Same plan every day, no forecast (uniform) | 2,137 | 84.2% | 248 |
| Historical map, same plan every day | 2,166 | 85.3% (83.6 to 87.0) | 246 |
| ERC only | 2,137 | 84.2% | 248 |
| LightGBM, new plan each day | 2,212 | 87.2% (85.6 to 88.6) | 247 |
| Perfect knowledge (ceiling) | 2,452 | 96.6% | 295 |

- **The daily forecast beats the fixed seasonal plan statewide:** +46 fires over two seasons (interval +31 to +60 fires), better in every resample. In the pilot it was +9 at K = 8.
- **Fleet size.** At K = 21 the gain over the map is +21; at K = 84 it is +13. Doubling the fleet from 42 to 84 adds 60 fires for LightGBM (1.4 per engine).
- **Large fires do not gain.** For fires of 10 acres or more, LightGBM and the map plan are within 1 fire of each other.
- **Yesterday's fire danger (ERC) gives no skill statewide** (ROC AUC 0.49). Its plans reach exactly what the uniform plan reaches, 29 fewer fires than the map.
- **The forecast is mostly about place.** The past fire rate gives 61% of LightGBM's gain; weather columns together about 11%.

**By unit (the same shared plans, K = 42).** The largest gains over the map:

| Unit | Fires | Stations only | Map plan | LightGBM | LightGBM gain over map | Engines per day (LightGBM) |
|---|---|---|---|---|---|---|
| LNU | 252 | 136 | 198 | 214 | +16 | 4.0 |
| SHU | 130 | 88 | 90 | 102 | +12 | 2.0 |
| SKU | 81 | 45 | 50 | 56 | +6 | 2.8 |
| HUU | 64 | 54 | 56 | 62 | +6 | 4.0 |
| AEU | 219 | 189 | 198 | 201 | +3 | 7.1 |
| NEU | 217 | 178 | 189 | 192 | +3 | 4.1 |
| TCU | 172 | 162 | 166 | 166 | 0 | 2.0 |
| LMU | 101 | 22 | 66 | 63 | −3 | 5.4 |

- Most of the gain comes from four northern units: LNU, SHU, SKU and HUU (+40 of the +46).
- LMU has the lowest station reach (22 of 101 fires). Engines there add 41 fires over stations alone.
- KRN has 40 fires beyond station reach and gets no engines from any plan. Candidate sites could reach 31 of them, and perfect foresight does. The forecasts rate other units' risk higher per engine. Worth a look before the report.
- TCU gains nothing over the map statewide, as in the pilot.
- `backtest_by_unit_statewide_recorded_stage2.csv` has every unit.

Sources: `backtest_statewide_recorded_stage2.csv`, `backtest_vs_map_statewide_recorded_stage2.csv`, `backtest_upside_statewide_recorded_stage2.csv`, `backtest_by_unit_statewide_recorded_stage2.csv`, `model_metrics_statewide_recorded_stage2.csv`, `model_feature_importance_statewide_recorded_stage2.csv`.

### Cloud run: stage 3 on every row (Nov 26)

**Why.** The 10% sample of no-fire rows (experiment 05) fits the 8 GB laptop. The full run checks that the sample didn't change the result.

**Where.** GitHub Codespaces on this private repo, 4 cores and 16 GB of memory (`.devcontainer/devcontainer.json`). It's the largest machine GitHub offers this repo. The cost is about $0.36 an hour.

**What runs.** Steps 09 and 11 take a fourth argument, `full`, which uses every training row. The run name ends in `_full`, so the 10% results stay as they are. The pilot rerun with the new code gave identical predictions, model and plans.

```
.venv/bin/python -I src/09_train_model.py recorded stage2 statewide full
.venv/bin/python -I src/11_stage_and_backtest.py recorded stage2 statewide full
.venv/bin/python -I src/12_compare_runs.py statewide_recorded_stage2 statewide_recorded_stage2_full
```

**Data.** The data isn't in git. These files are uploaded to the machine (about 430 MB, all from public sources): `features_statewide`, `cell_traits_statewide`, `drive_times_statewide`, `sites_statewide`, `predictions_statewide_recorded_stage2` (data/processed) and `fpa_fod_ca_matched` (data/interim). The tables and figures come back to the laptop and are committed from there. The machine is deleted afterwards.

**Result (Nov 27): the full run confirms the 10% result.** Training used all 5,285,772 rows of 2012 to 2017. The runs took 110 minutes (step 09, peak 7.4 GB), 36 minutes (step 11) and 120 minutes (step 12). All 19 result files came back with matching checksums, and the machine was deleted.

| Test years 2019 to 2020 | 10% sample | Every row | Difference (90% interval) |
|---|---|---|---|
| LightGBM ROC AUC | 0.8451 | 0.8449 | −0.0002 (−0.0008 to +0.0005) |
| LightGBM top-10% daily capture | 53.3% | 53.2% | −0.04 points (−0.6 to +0.6) |
| Logistic ROC AUC | 0.8352 | 0.8369 | +0.0017 (+0.0009 to +0.0025) |
| LightGBM fires within reach, K = 42 | 2,212 | 2,213 | +1 |
| LightGBM gain over map, K = 42 | +46 (+31 to +60) | +47 (+32 to +62) | +1 |
| Logistic fires within reach, K = 42 | 2,195 | 2,201 | +6 |

- At K = 21 and K = 84, LightGBM changes by +3 fires.
- By unit, the pattern is the same: the gain is in LNU, SHU, SKU and HUU; TCU 0; LMU −3; KRN gets no engines. Only LNU moves by more than 1 fire (+16 to +11).
- Logistic regression gains a little from every row, but it stays below LightGBM.
- The 10% sample stands as the main stage 3 run. The full run is the robustness check for the report (`compare_statewide_recorded_stage2_full_vs_statewide_recorded_stage2.csv`, `compare_backtest_statewide_recorded_stage2_full_vs_statewide_recorded_stage2.csv`).

### Seasonal plans and the spring plan (Dec 8)

**Why.** The deck (Dec 4) reported one plan per summer at 2,215 fires. That plan sums the same summer's daily LightGBM forecasts. Each forecast uses the previous day's weather, so the plan can only be built after the summer ends. Step 13 tests seasonal plans that CAL FIRE could build before June 1.

**The spring plan.** For plan year Y, run the step 09 model on Y's rows with every non-weather feature as it is (calendar, cell traits, recreation places, past fires from earlier seasons only). Replace the 20 weather columns with typical weather. Two definitions were fixed before the first run:
- **Main:** for each cell and summer day, the mean of each weather column over every summer before Y.
- **Check:** predict Y once with each earlier summer's real weather, then average the predictions.

**Result: test summers 2019 and 2020, 42 engines, 2,538 fires** (`seasonal_plans_statewide_recorded_stage2.csv`). Intervals: 1,000 resamples of the 244 test days, paired by day, seed 15774. Each is the difference in the share of fires within reach, times 2,538.

| Policy | Built before the summer? | Fires within reach | Against daily plans (90% interval) |
|---|---|---|---|
| Stations only | yes | 1,995 | −217 (−243 to −191) |
| Historical map, 2012 to 2017 | yes | 2,166 | −46 (−60 to −31) |
| Map rebuilt each year | yes | 2,204 | −8 (−23 to +8) |
| LightGBM, last summer's forecasts | yes | 2,193 | −19 (−31 to −7) |
| **LightGBM, spring, typical weather (main)** | yes | **2,219** | +7 (−5 to +19) |
| LightGBM, spring, past summers' weather (check) | yes | 2,192 | −20 (−31 to −9) |
| LightGBM, new plan every day | each morning | 2,212 | baseline |
| LightGBM, same summer's forecasts | no (hindsight) | 2,215 | +3 (−8 to +15) |
| Perfect foresight | no (hindsight) | 2,452 | +240 (+213 to +269) |

What it shows:
- **The spring plan is about as good as daily plans.** The main version ties them. The check version reaches 20 fewer, and its interval excludes zero. The team reports the range, 2,192 to 2,219.
- **The two versions differ by a few close site choices in 2020.** In 2019 every version reaches 848 to 853 fires. In 2020 they fall into two groups, 1,342 to 1,345 fires or 1,367 to 1,371 (main 1,371, check 1,344). Each spring plan shares 38 to 42 of its 42 sites with the hindsight plan.
- **Weather barely moves the plan.** Built from any single earlier summer's weather, the spring plan reaches 2,191 to 2,215 fires (`seasonal_plans_by_weather_year_statewide_recorded_stage2.csv`).
- **Timing matters.** Last summer's forecasts reach 2,193 fires, 19 fewer than daily plans. The spring plan uses the current fire history and the plan year's calendar.
- **Most of the gain over the 2012 to 2017 map comes from updating the fire history.** The map rebuilt each year comes within 8 fires of daily plans.
- **The daily plans have a stable core, not a fixed plan.** Over the 244 test days they use 153 different sites. 14 sites hold an engine every day, and 32 on at least 90% of days. Together they form 221 different daily plans (`daily_plan_stability_statewide_recorded_stage2.csv`). The deck's "38 of 42 engines stayed in place every day" does not match these plans.

**Checks.** Step 13 reproduces step 11's daily, perfect-foresight, stations-only and map results exactly, and the saved model reproduces step 09's forecasts (largest gap 3.6e-09).

### What option 1A shows

The forecast now knows where fires start, and it beats a seasonal map. But the staging gain is small for two reasons:

1. 88.5% of recorded wildfires start within reach of a station. Staging can only change the other 85.
2. The forecast's skill is mostly about place, and a fixed plan already covers the best places. The forecast adds little about which day.

This supports the main finding proposed in the decision document: in summer, where engines wait matters more than which day they move.

### Main finding: context for the team's wording (Nov 24)

The team will write its own wording (gate decision A). These measured points are the context for it. All are stage 2 LightGBM, plan weight 1 + log(1 + homes), test years 2019 to 2020, 741 recorded wildfires.

- **Place dominates.** Stations alone reach 656 fires (88.5%). The past fire rate takes 52% of LightGBM's gain. All weather together takes under 9%.
- **The daily gain is small but measurable.** With 8 engines the daily plan reaches 677 fires and a fixed seasonal plan reaches 668: +9 (+3 to +15). From 8 to 20 engines every interval is above zero.
- **Fleet size matters more.** Going from 8 to 20 engines adds 16 fires (+10 to +23), more than the daily forecast adds over the fixed plan.
- **The ceiling is far away.** Perfect foresight reaches 724. The forecast captures about a sixth of the gap between the fixed plan and perfect foresight at K = 8.
- **The wording proposed in the gate brief** (not adopted): "Where engines wait matters most. A daily forecast adds a small but measurable gain: about 9 more of 741 fires with today's fleet."

### The pilot model on the satellite label (Nov 15, comparison run)

Step 09 (`satellite`) trained five forecasts on 2012 to 2022, chose settings on 2023, and scored them once on 2024 to 2025 (59 fire events).

| Forecast | What it uses | ROC AUC (0.5 = random) | Fires in the top 10% of cells each day (10% = random) | 90% interval |
|---|---|---|---|---|
| Base rate | Nothing. Same value everywhere. | 0.500 | 13.6% | 6.4% to 20.3% |
| Fire danger only | Yesterday's energy release component | 0.505 | 6.8% | 1.9% to 13.3% |
| Historical map | Each cell's past fire rate. No weather. | 0.571 | 13.6% | 6.3% to 21.3% |
| Logistic regression | All 28 features | 0.559 | 11.9% | 4.8% to 18.4% |
| LightGBM | All 28 features | 0.631 | 16.9% | 8.7% to 25.6% |

How to read this:

- **No model is clearly better than random at the top of the ranking.** Every interval includes 10%, or nearly so. The base rate row is a random ranking, and it scored 13.6% by luck. That shows how much noise 59 events carry.
- **LightGBM is the best, by a small margin.** It beats the fire-danger-only forecast in 97% of resamples. It does not beat the historical map (66% of resamples, where 50% means no difference).
- **Fire danger alone has no skill here.** Its ROC AUC is 0.505.
- **LightGBM memorizes the training years.** Its ROC AUC is 0.865 on the training years and 0.631 on the test years.
- **Cell traits matter more than weather.** In LightGBM, cell traits (roads, fuel, housing) give 60% of the model's gain, weather 35%, and calendar 5%.

Two checks showed that this is a real finding and not a pipeline error:

- **Same-day weather is no better than prior-day weather.** Alone, maximum temperature ranks fire rows with ROC AUC 0.560 from the prior day and 0.564 from the same day. A perfect weather forecast would not fix the result. (One-off check, not in a committed table.)
- **Fire events are sparse.** 739 of the 1,033 cells had no fire event in 14 years. Only 21 of the 59 test events started in a cell that had an event in the training years.

Why the signal is weak, in our reading:

- In June to September the foothills are hot and dry on almost every day. Weather differs little between a fire day and a normal day.
- Most summer fires in this region start from human activity, which weather does not drive.
- The label is noisy (limitations 1 and 2).
- One region holds few events.

What this means for the project: the staging model can still run, and the backtest will still compare policies. But the daily forecast may not beat a fixed seasonal plan built from the historical map. If that holds after stages 2 and 3, it is a valid result to report: it says daily restaging adds little in summer.

### Pilot coverage

Step 10 built a road network of 8.9 million points from OpenStreetMap and computed the fastest route from each source to each cell.

| Measure | Value |
|---|---|
| Candidate staging sites (10 km lattice, moved to the nearest public road) | 305 |
| Fire stations used (active, not volunteer-staffed) | 171 |
| Study cells a station reaches within 20 minutes | 634 of 1,033 (61.4%) |
| Cells with no station in reach | 399 |
| Of those, cells a staging site can reach | 255 |
| Station coverage with the straight-line fallback | 77.4% |

The fallback (straight line x 1.4 at 35 mph) overstates coverage in the foothills: 77.4% against 61.4% by road. Use road times for the main results.

### Pilot staging and backtest on the satellite label (Nov 15, comparison run)

Step 11 solves a maximal covering model: place K engines at candidate sites to cover the most risk within 20 minutes. Cells that a station already reaches add nothing, so engines go where stations do not reach.

**The decision day.** The rule was fixed in advance: the test day with the most fire events. That is 2025-09-02, with 7 fire events. Stations reach 5 of them. Every policy with 10 engines also reaches 5. Perfect foresight reaches 6.

**The backtest.** Fire events within 20 minutes of a station or a staged engine, 2024 to 2025, of 59:

| Policy | K = 5 | K = 10 | K = 20 | K = 40 |
|---|---|---|---|---|
| Stations only | 44 | 44 | 44 | 44 |
| Uniform (homes only, same plan every day) | 47 | 49 | 51 | 52 |
| Historical map (same plan every day) | 48 | 49 | 50 | 53 |
| Fire danger only | 47 | 49 | 51 | 52 |
| Logistic regression | 47 | 50 | 51 | 53 |
| LightGBM | 47 | 49 | 51 | 52 |
| Perfect foresight | 57 | 57 | 57 | 57 |

- Staging helps: 10 engines add 5 fire events (74.6% to 83.1%; 90% interval for 83.1% is 76.3% to 90.6%).
- No forecast differs from a fixed plan by more than one fire event.
- Only 15 of the 59 fire events start outside station reach. The backtest has very little to measure with.
- Plans built without the homes weight give the same result, so the weight is not the cause.

### The label experiment

`src/experiments/exp01_recorded_label.py` kept the features and the model and swapped the label for the USFS wildfire record (4,464 fire events in the pilot region, 2012 to 2020). Train 2012 to 2017, test 2019 to 2020.

| Label | Test fire events | ROC AUC | Fires in the top 10% of cells each day |
|---|---|---|---|
| Satellite | 58 | 0.546 | 13.8% |
| Recorded wildfires | 725 | 0.819 | 50.3% |

The staging replay with the recorded-wildfire forecast still shows a small gain over the historical map: between -1 and +7 fires of 741, by fleet size. 88.5% of recorded wildfires start within station reach. The decision document gives the full tables and what they mean.

## Known limitations

`Known Limitations - Labels.md` holds the full evidence for the label limits. Limits of the recorded-wildfire label (main label from Nov 18):

- **A. It ends in 2020.** The test years are 2019 and 2020. Nothing after 2020 is tested.
- **B. The test years are unusual.** 2019 had 303 recorded wildfires in the pilot region and 2020 had 438, against 452 to 617 in each training year. 2020 had the August lightning siege.
- **C. Most recorded fires are small and near people.** 93% are under 10 acres. Population and road length give 45% of the model's gain.
- **D. Causes are often missing.** 31% of the pilot's recorded fires have no cause. Fireworks are undercounted in the cause codes.

Limits of the satellite label (now the comparison run and a second outcome):

1. **The satellite sees few small fires.** It saw 4.0% of recorded wildfires in the study population, and 0.6% of those under 0.25 acres. The label means "a fire that grew large or hot enough to see".
2. **About half of the summer labels have no wildfire record.** 47.1% statewide and 39.1% in the pilot region. Some are probably planned burns.
3. **Autumn is not covered.** October and November hold 10.2% of the acres burned in the study area and include major wind-driven fires.
4. **No public record removes private planned burns.** CAL FIRE's burn permit records are not public.
5. **The test years have no label check.** The wildfire database ends in 2020.

Limits outside the labels:

6. **Few positive examples (satellite label).** The satellite run has 59 fire events in its test years, so its metrics carry wide uncertainty. The recorded label has 725 test fire rows.
7. **The forecast adds little to staging.** On the recorded label the forecast is strong (ROC AUC 0.828 with stage 2 features), but plans built from it gain 9 fires of 741 over a fixed plan at K = 8 (+3 to +15), and at most 14 at any fleet size. On the satellite label the forecast had little skill.
8. **The pilot region is not one command.** A duty chief works for one unit. The four units span both CAL FIRE regions. Gate decision E (Nov 24): train on the four units and report staging for one unit, Tuolumne-Calaveras (TCU).
9. **Station types are not confirmed.** Step 10 reads the codes FSA, FSB, FSAB, FSL and FSCC as fire stations and drops volunteer-staffed ones. We have not confirmed the codes against CAL FIRE's documentation. A state-only version is saved as a sensitivity (56.3% of cells against 61.4%).
10. **Housing and roads are fixed in time.** Housing is from the 2020 Census and roads are from a 2026 map. Both are used for all years.
11. **Road access and speeds.** Step 10 keeps private roads and drops roads closed to all traffic. Speeds come from the road class, not from posted limits. There is no traffic, slope or turn delay.
12. **Laptop limits.** Stage 3 runs on the laptop. Training uses all fire rows and 10% of no-fire rows (experiment 05). The cloud run on every row (Nov 27) gives the same result, so this limit does not change any finding.
13. **One recheck is pending.** The two newest downloads (prescribed fires, unit boundaries) passed their record-count check. The full `verify` command has not run since they were added.
14. **The backtest has little to measure.** Stations already reach 75% of the satellite fire events and 88.5% of recorded wildfires. Staging policies differ only on the rest.
15. **The staging model treats every engine as free all day.** One engine can "cover" several fires at once. Experiment 04 measured how much this matters, assuming one engine per fire from its nearest station. Over 2012 to 2020, every station within 20 minutes was already busy for 1.0% to 1.4% of fires: 4 to 6 per season, and 2 to 3 large fires in nine seasons. In the 2019 to 2020 test years it was 0 to 1 fire, so the backtest counts are barely affected. CAL FIRE often sends several engines to a new fire, so the real share is probably higher.
16. **Lightning columns undercount at the study area's edge.** Step 01b downloaded only tiles that hold a study cell. 54% of study cells miss at least one of the 9 tiles in their block; the average cell has 7.7 of 9. Missing tiles count as 0. Lightning data ends in 2020, and days are UTC, so evening storms arrive one day late.

## Next steps

| Order | Step | Target date |
|---|---|---|
| 1 | Team reads the final status and the stage 3 result, including the cloud check. | Next team meeting |
| 2 | Write the main finding's wording (gate decision A), now with the statewide result. | Before the deck |
| 3 | Build the deck from "Final status and answers for the deck and report": statewide as the main result, the pilot (TCU) as the worked example, the negative results as findings. | Dec 4 |
| 4 | Write the report (10 to 15 pages). | Dec 9 |
| Optional | Look at why no plan sends Kern (KRN) an engine. | Before the report |

Dec 8: the team chose the spring LightGBM plan (step 13) as its recommendation. Before the report goes in, one teammate edits the Word file and a second checks every number against `outputs/tables/`. If the team presents again on Dec 9, fix slide 9 ("38 of 42" does not match the daily plans: 14 sites hold an engine every day) and say "about 200 more fires".

Done since the last update: statewide steps 07, 07b, 08 and 10 (Nov 24); the lightning download and its data check, the lightning feature design and step 08b (Nov 25); statewide steps 09, 11 and 12, and the lightning rule (Nov 25 to 26); the cloud run on every row (Nov 26 to 27). The neighbor-tile download (former step 2b) is not needed: lightning failed the rule.

## Open questions

All questions from Nov 18 and the gate questions A to F are answered. See the Nov 23 and Nov 24 rows in "Decisions made".

None are open.
