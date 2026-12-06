# Known Limitations: Ignition Labels

Last updated: 2026-11-18. Owner: project team. Read this before you write the data, results or limitations sections of the final report.

## Summary

**The main label changed on 2026-11-18.** The model now learns from official wildfire records (USFS FPA FOD), not from satellite fire detections. The team chose this as option 1A in `Decision - Forecast Signal Options.md`. The new label has its own limits: see "The recorded-wildfire label" below.

Limitations 1 to 4 describe the satellite label. They still matter for two reasons. The satellite events remain a second outcome in the backtest: the fires that grew large enough to see. And limitations 3 and 4 explain why the project covers June to September only.

The satellite label gave one consistent label for 2012 to 2025. It also brought four weaknesses:

1. The satellite sees few small fires.
2. About half of the summer label events have no official wildfire record.
3. October and November are held out of training, so the model does not cover autumn.
4. No public record lets us remove private planned burns.

Each weakness below has its evidence, its effect on the model, and the wording we suggest for the report.

## Terms

| Term | Meaning |
|---|---|
| Event | A group of satellite detections that are close in space and time. Built in step 03. |
| Ignition | The first detection of an event. |
| Wildfire record | A fire in the USFS database FPA FOD. It covers California through 2020. The main label from 2026-11-18. |
| Study population | Events in grid cells where State Responsibility Area (SRA) is more than half the cell. |
| Main label (satellite) | An event from June to September that is not cropland and not a recorded burn. The model trained on these until 2026-11-18. |
| Autumn holdout | The same, for October and November. The model does not train on these. |

## Decisions that this document records

| Date | Decision | Made by |
|---|---|---|
| 2026-11-12 | Training labels come from one source (S-NPP satellite) for all years. No mixed sources. | Elliot |
| 2026-11-13 | Try to keep October and November by filtering planned burns with CAL FIRE records (Option C). | Team |
| 2026-11-13 | The filter test failed (limitation 4). Train and report on June to September. Hold out October and November as a separate sensitivity run. Keep the burn flag as a column. | Elliot, on the test result |
| 2026-11-13 | Build the pilot in four CAL FIRE units of the central Sierra foothills (NEU, AEU, TCU, MMU) before the statewide run. | Elliot, on the unit counts |
| 2026-11-18 | Train on recorded wildfires (FPA FOD) instead of satellite events (option 1A). Still one label source for all years. Test years become 2019 to 2020. | Team |

## Limitation 1: the satellite sees few small fires

**Evidence.** Step 05 compared 19,086 recorded wildfires (2012 to 2020, June to November, study population) with the satellite detections.

| Fire size | Recorded fires | Seen by the satellite |
|---|---|---|
| Under 0.25 acres | 10,256 | 0.6% |
| 0.25 to 10 acres | 7,221 | 3.0% |
| 10 to 100 acres | 1,064 | 18.0% |
| 100 to 300 acres | 264 | 31.8% |
| 300 to 1,000 acres | 123 | 62.6% |
| 1,000 to 5,000 acres | 85 | 77.6% |
| 5,000 acres or more | 73 | 95.9% |
| All sizes | 19,086 | 4.0% |

**Effect on the model.** The label means "a fire started here and grew large or hot enough for the satellite to see it". It does not mean "a fire started here". The model can't learn about fires that crews put out when they were small.

**Timing.** When the satellite does see a recorded fire, the first event is on the discovery day in 63% of cases and one day later in 27% (all California). A one-day delay can put the label on the wrong day for the weather features.

**Report wording.** State the label meaning in the data section. Do not call the forecast "ignition probability" without this qualifier.

## Limitation 2: about half of the summer labels have no wildfire record

**Evidence.** Study population, June to September, 2012 to 2020, cropland removed: 1,078 events. 524 of them (48.6%) match no wildfire record. After the burn flag, the share is 47.1%.

**What the unmatched events can be.** We do not know the mix. The candidates are:

- planned burns with no public record
- real fires that are missing from the wildfire database
- real fires whose recorded place or date is too far off to match
- other heat sources that the filters in step 03 did not remove

**Effect on the model.** Some label events are not wildfires. The model can learn where and when people burn on purpose, and the staging plan can then cover the wrong cells. We can't measure the size of this effect directly.

**The test years have no check.** The wildfire database ends in 2020. We validated the labels for 2012 to 2020 only. The test years 2024 and 2025 use the same rules, but nothing confirms their label quality.

**Planned checks (handoff plan, phase 4).** Train a second model on events with 2 or more detections and compare the results. Single detections are 45% of the main labels and are the least reliable.

**Report wording.** Report the 47.1% figure in the limitations section. Describe the model as a forecast of satellite-detected fire starts.

## Limitation 3: October and November are not covered

**Evidence.** In the study population, 908 of 1,014 October to November events (89.5%) match no wildfire record. The summer figure is 48.6%. Large autumn events are also unmatched, so this is not a small-fire effect. Our reading is autumn pile burning, which is legal after the first rains. We did not confirm this.

**What the holdout leaves out.** Recorded wildfires in SRA-majority cells, 2012 to 2020 (step 06, `recorded_wildfires_by_season.csv`):

| Season | Recorded wildfires | Share of fires | Fires of 300 acres or more | Share of acres burned |
|---|---|---|---|---|
| June to September | 15,518 | 60.1% | 254 | 87.3% |
| October to November | 3,568 | 13.8% | 27 | 10.2% |
| December to May | 6,732 | 26.1% | 36 | 2.6% |

**Effect on the model.** The model makes no claim for October and November. Those months hold 10.2% of the acres burned, and they include some of California's most destructive wind-driven fires (for example Tubbs in October 2017 and Camp in November 2018). A duty chief can't use this model for autumn wind events.

**Report wording.** Scope every result to "June to September". Name autumn as the main gap in coverage, not as a detail.

**Sensitivity run.** Score the June to September model on the autumn holdout events and report the result apart from the main results. Read a weak result with care: most autumn events are probably not wildfires.

## Limitation 4: no public record removes private planned burns

**What we tested.** CAL FIRE publishes a statewide prescribed fire layer with 11,975 burn outlines from many agencies. Step 06 flags an event when its ignition point is within 1 km of an outline and its date is from 1 day before the burn's start to 2 days after its end.

**Result.** Study population, 2012 to 2020 (step 06, `labels_by_season.csv`):

| Season | Events with no wildfire record | Explained by a recorded burn | Explained by chance | Events with a wildfire record that the flag removes |
|---|---|---|---|---|
| June to September | 524 | 33 (6.3%) | 0.6% | 3 of 554 |
| October to November | 908 | 82 (9.0%) | 0.0% | 0 of 106 |

The flag is accurate but small. The October to November unmatched share moves from 89.5% to 88.6%. A wider distance rule does not help (9.1% at 2 km).

**Why the layer is not enough.**

- The publisher states that the layer "does not include complete data for all agencies".
- The US Forest Service supplies 69% of its records since 2012. Those burns are on federal land, not SRA land.
- 1,773 records have no start date, so the flag can't use them. That includes 300 of 1,058 records for 2019 and 416 of 733 for 2020.
- Coverage is uneven. The flag explains 21% and 26% of the autumn events in 2018 and 2019, and 1% to 12% in the other years.

**Private burn permits.** CAL FIRE runs a burn permit system, and it probably records most private pile burns. The public can submit a permit there but can't read the records. The records hold applicants' names and contact details. We did not use them.

**Effect on the model.** Planned burns stay in the labels wherever no public record exists. This adds to limitation 2.

**Possible fix, not started.** Ask CAL FIRE for a permit extract with no personal fields (place, dates, acres). We do not know how long a request takes. It is a risk against the December 9 deadline.

## The recorded-wildfire label (main label from 2026-11-18)

The pilot region has 4,464 recorded wildfires in June to September, 2012 to 2020, on 4,326 cell-days (step 08). The limits below apply to every result of the option 1A run.

**It ends in 2020.** The record (FPA FOD, 6th edition) has no fires after 2020. The split is train 2012 to 2017, validation 2018, test 2019 to 2020. Nothing after 2020 is tested.

**The test years are unusual.** The pilot region had 303 recorded wildfires in 2019 and 438 in 2020. Each training year had between 452 and 617. 2020 also had the August lightning siege.

- Effect: the forecast predicts about 1.4 times as many fires as the test years had (step 09, `predicted_per_observed` = 1.42). In 2018, the validation year, it predicted the right number (0.995).
- Effect on the plans: none. The staging model compares cells within one day, so the overall size of the probabilities does not change a plan.
- Report wording: say that the probabilities are too high for 2019 and 2020, and that the ranking of cells is not affected.

**Most recorded fires are small.** 4,138 of the 4,464 (93%) are under 10 acres. 326 reached 10 acres or more. The label means "a fire that someone reported", most often one that crews put out early. That fits the project's aim of catching fires small.

**It follows where people are.** Population and road length give 45% of the LightGBM model's gain. Our reading, not tested: the record shows where fires start near people, and also where people notice and report them.

**Causes are often missing.** 1,392 of the 4,464 fires (31%) have no recorded cause. Cause codes also undercount fireworks: In SRA-majority cells statewide, July 4 has about 2.3 times the fires of an average summer day (288 fires over 9 years), but only 75 summer fires in those cells are coded as fireworks. (One-off check on 2026-11-18, not in a committed table.) Holiday features must use the date, not the cause code.

**Most recorded fires start near a station.** In 2019 and 2020, 656 of 741 (88.5%) started within 20 minutes of a fire station by road. Staging can only change the outcome for the other 85.

## Other label limits

- **Cropland.** Step 04 flags events where agriculture covers half or more of a 750 m square. The fuel map classes some pasture and orchards as grass, so those field burns are not flagged.
- **Fuel map year.** The fuel map is from 2016 and is used for all years. We chose it so that 2024 to 2025 burn scars do not leak into the features.
- **Few positive examples.** The main label has 1,664 events in SRA-majority cells over 14 years, about 119 per year. The test years 2024 and 2025 have 269. This is roughly 1 event per 7,400 cell-days, so test metrics carry wide uncertainty.
- **Fewer still in the pilot region.** The pilot region (CAL FIRE units NEU, AEU, TCU and MMU) has 370 main label events: 311 in the training years and 59 in the test years. No single unit has more than 148. The pilot region has the better label quality: 39.1% of its events have no wildfire record, against 47.1% for all SRA-majority cells.

## Where each number comes from

| Number | Script | Table in `outputs/tables/` |
|---|---|---|
| Detection rate by fire size, timing | `src/05_validate_labels.py` | `validation_detection_by_size.csv`, `validation_lag.csv` |
| Cropland flag effect | `src/05_validate_labels.py` | `validation_cropland_effect.csv` |
| Unmatched share by season, burn flag effect | `src/06_define_labels.py` | `labels_by_season.csv` |
| Burn flag under other distance rules | `src/06_define_labels.py` | `prescribed_burn_flag_sensitivity.csv` |
| Burn flag coverage by year | `src/06_define_labels.py` | `prescribed_burn_flag_by_year.csv` |
| Label events per year | `src/06_define_labels.py` | `labels_by_year.csv` |
| Label events per CAL FIRE unit, pilot region | `src/06_define_labels.py` | `labels_by_unit.csv` |
| Recorded wildfires per year, pilot region | `src/08_build_features.py` | printed output |
| Calibration on the recorded label | `src/09_train_model.py recorded` | `model_metrics_pilot_recorded.csv` |
| Feature gain shares, recorded label | `src/09_train_model.py recorded` | `model_feature_importance_pilot_recorded.csv` |
| Recorded wildfires by season | `src/06_define_labels.py` | `recorded_wildfires_by_season.csv` |

The tables are stored in GitHub with the code. If a script or rule changes, rerun it and update the numbers in this document.

## Open questions for office hours (November 20)

1. Is "satellite-detected fire start" an acceptable label, given that 47.1% of summer events have no wildfire record?
2. Is a June to September scope acceptable, with autumn reported as a held-out sensitivity run?
3. Should the main evaluation also report results on the events that do match a wildfire record (2012 to 2020 only)?
