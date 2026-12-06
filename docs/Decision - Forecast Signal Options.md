# Decision Needed: How to Get a Stronger Forecast Signal

Date: 2026-11-15. For: the project team. Decide before office hours on November 20 if possible.

**Decided on 2026-11-18:** option 1A, with holidays from option 1C added on top. See `Project Status.md` for the results.

## The decision

The pilot runs end to end, but the forecast is too weak to change where engines go. The team must choose one path:

- **Option 1.** Add another data source that improves the signal.
- **Option 2.** Stay on the current path and rely on the statewide run, which has more fire events.

This document gives the evidence, the cost of each option and a recommendation.

## What the pilot showed

The pilot covers four CAL FIRE units in the central Sierra foothills: 1,033 study cells, June to September. The test years are 2024 and 2025, with 59 satellite fire events.

### Finding 1: the pipeline works

Every part runs and connects: features, forecast, road network, drive times, staging model and backtest. This was the purpose of the pilot.

- Fire stations reach 634 of the 1,033 cells (61%) within 20 minutes.
- Candidate staging sites can reach 255 of the other 399 cells.
- The staging model solves in a fraction of a second per day.

### Finding 2: staging helps, but the forecast does not

The backtest replays each test day. It counts the fire events that started within 20 minutes of a station or a staged engine. This table is for 10 mobile engines.

| Policy | What decides the plan | Fire events within reach (of 59) | Share |
|---|---|---|---|
| Stations only | No mobile engines | 44 | 74.6% |
| Uniform | Homes near each cell. Same plan every day. | 49 | 83.1% |
| Historical map | Past fire rate per cell. Same plan every day. | 49 | 83.1% |
| Fire danger only | Yesterday's fire-danger index | 49 | 83.1% |
| Logistic regression | Daily forecast | 50 | 84.7% |
| LightGBM | Daily forecast | 49 | 83.1% |
| Perfect foresight | The day's real fires. The ceiling. | 57 | 96.6% |

- **Staging adds coverage.** Ten engines raise the count from 44 to 49.
- **The forecast adds nothing.** Every policy lands within one fire event of the fixed plans. The result is the same for 5, 20 and 40 engines.
- **A good forecast would be worth a lot.** Perfect foresight reaches 57. The gap from 49 to 57 is the prize.

Source: step 11, `outputs/tables/backtest_pilot_satellite.csv`.

### Finding 3: the cause is the label, not the features

We ran three checks.

| Check | Result | Conclusion |
|---|---|---|
| Use same-day weather, not prior-day | Same score (0.564 against 0.560) | A better weather forecast does not help. |
| Build plans without the homes weight | Same result (49 or 50 of 59) | The weight does not hide the forecast. |
| Keep the features and the model, swap the label | Much stronger forecast (table below) | The label is the limit. |

The third check is the important one. It trained the same LightGBM model on the same 28 features with the same years. Only the label changed. The second label is the USFS wildfire record (FPA FOD), which we already hold. It has 4,464 fire events in the pilot region for 2012 to 2020, against 370 satellite events for 2012 to 2025.

Train 2012 to 2017, test 2019 to 2020:

| Label | Fire events in training | Fire events in test | ROC AUC (0.5 = random) | Fires in the top 10% of cells each day (10% = random) |
|---|---|---|---|---|
| Satellite | 156 | 58 | 0.546 | 13.8% |
| Recorded wildfires | 3,081 | 725 | 0.819 | 50.3% |
| Historical map, on recorded wildfires | 3,081 | 725 | 0.753 | 40.6% |

With recorded wildfires, the top 10% of cells each day hold half of the fires. The model also beats the historical map by 10 points.

Source: `src/experiments/exp01_recorded_label.py`, `outputs/tables/experiment_label_forecast_pilot.csv`.

### What finding 3 means for the satellite data

Finding 3 does not say that the satellite data is useless. It says that the satellite data is a poor training label for this region and season.

The satellite data was never an input to the model. It was only the label, which is the answer the model learns to predict. The experiment did not test satellite data as a feature.

Why it is a poor label here:

- **Few events.** 370 in 14 years, against 4,464 recorded wildfires in 9 years.
- **Noise.** 39% of the pilot's satellite events have no wildfire record.
- **A hard kind of fire.** The satellite sees fires that grew large. Recorded wildfires of 10 acres or more are also hard to predict (ROC AUC 0.626). Part of the problem is the kind of fire, not the instrument.

What the satellite data is still good for:

- **Validation.** It gave the detection rate by fire size. That stays in the report as the data-quality section.
- **Recent years.** It is the only source we hold for 2021 to 2025.
- **A second outcome measure.** The fires it sees are the ones that grew large. The report can state how many of those started within reach of an engine.

Limit: the experiment covers one region. The satellite label is not tested statewide.

### Finding 4: a strong forecast is mostly a good map

This finding limits what any option can deliver. Read it before you choose.

**The signal is about place, not about the day.** A model with weather and calendar only, and no cell traits, scores 0.584 on recorded wildfires. Weather gives 11% of the full model's gain. The model knows where fires start. It knows little about which day.

**Most recorded fires already start near a station.** In 2019 and 2020, 656 of 741 recorded wildfires (88.5%) started within 20 minutes of a station. Staging can only help with the other 85, and sites can reach 68 of them.

**So the staging gain from the strong forecast is small.** Replay of 2019 to 2020 with recorded wildfires:

| Mobile engines | Historical map | LightGBM forecast | Difference | Perfect foresight |
|---|---|---|---|---|
| 5 | 660 | 667 | +7 | 724 |
| 10 | 672 | 671 | -1 | 724 |
| 20 | 679 | 684 | +5 | 724 |
| 40 | 703 | 703 | 0 | 724 |

The forecast is ahead in two of four cases and never by more than 7 fires of 741. Plans built without the homes weight give +9 and +10 at 10 and 20 engines, and -3 at 5 engines.

**The two labels describe different fires.** A model trained on recorded wildfires scores only 0.580 on the satellite events of 2024 to 2025. Recorded wildfires of 10 acres or more are also hard to predict (0.626). The predictable fires are the small, human-caused ones near roads and homes. The fires that grow large are hard to place under either label.

**More fire events alone do not help much.** With recorded wildfires, the score is the same with 1,127 training events (0.821) as with 3,081 (0.819).

## Option 1: add another data source

There are three versions. They differ in what the new source is used for.

### Option 1A: use recorded wildfires as the label

Train and test on the USFS wildfire record. The test years become 2019 and 2020.

- **Evidence:** in hand (finding 3). ROC AUC 0.819 against 0.546.
- **Data:** already downloaded and matched to grid cells. No new download.
- **One source:** the label comes from one source for all years. This keeps Elliot's rule against mixed label sources.
- **Statistics:** 725 test fire events against 59. The confidence intervals become about 3 times narrower.
- **Fit to the project:** the record includes small fires that crews put out. That is the target of "Catch It Small". The satellite label only sees fires that grew.
- **Cost:** the test years are 2019 and 2020, not 2024 and 2025. The record ends in 2020.
- **Cost:** 2020 had the August lightning siege, so it is not a typical year.
- **Cost:** this replaces the handoff's decision to use satellite labels. The satellite work becomes the label-validation section of the report.
- **Effort:** about 2 days. The grid, coverage, staging model and backtest do not change. Steps 08, 09 and 11 need a label setting and new split years.

**How option 1A changes the split.** The wildfire record ends in 2020. The usable years drop from 14 to 9, and the split moves earlier. It is still a split by time order.

| Set | Current split | Option 1A split |
|---|---|---|
| Train | 2012 to 2022 | 2012 to 2017 |
| Validation | 2023 | 2018 |
| Test | 2024 to 2025 | 2019 to 2020 |

Fewer years, but far more fire events (pilot region):

| Set | Rows under 1A | Fire events now (satellite, current split) | Fire events under 1A (recorded) |
|---|---|---|---|
| Train | 756,156 | 287 | 3,081 |
| Validation | 126,026 | 23 | 520 |
| Test | 252,052 | 59 | 725 |

The validation year gains the most. Settings chosen on 520 fire events are far more reliable than settings chosen on 23.

What option 1A gives up:

- **Recent years.** 2021 to 2025 drop out of training and testing. The weather and other features exist for those years, but the label does not.
- **Training length.** 6 training years, not 11.
- **A typical test period.** 2020 had the August lightning siege, so one of the two test years is unusual.

Option 1B exists to get the recent years back, at the cost of a second label source.

### Option 1B: 1A plus a recent incident source

Add an incident source for 2021 to 2025 (for example the NIFC incident records), so that the test years stay recent.

- **Benefit:** test years 2024 and 2025.
- **Cost:** two label sources. A change of source in 2021 can look like a change in fire activity. Elliot decided against this on November 12.
- **Cost:** the source is not checked. We do not know its coverage of small fires or its quality before 2021.
- **Effort:** unknown, at least 3 to 4 days.

### Option 1C: add sources that carry day-to-day signal

Add features that change by day: lightning strikes, public holidays, and power lines combined with wind.

- **Evidence:** lightning fires are the weather-driven ones. For natural-cause fires, weather gives 47% of the model's gain and a weather-only model scores 0.704. They also start in remote places: 40% start outside station reach, against 12% for human-caused fires.
- **Limit:** natural-cause fires are few. The pilot had 20 in 2019 and 2020.
- **Limit:** the sources are not checked. Public lightning data may be hard to get.
- **Effort:** holidays take an hour. Lightning and power lines take 2 to 4 days each, if the data is available.
- **Note:** 1C can be added to 1A. It is the only version aimed at the day-to-day gap in finding 4.
- **Holidays do not change the time frame.** A holiday feature is a calendar column, for example "is this July 4" or "is this a holiday weekend". It comes from the date, so it exists for every year and fits any split. It is not tested yet. Expect a small effect.

## Option 2: stay on the current path

Keep the satellite label. Add the stage 2 features (lags, days since rain, past fire rate per cell). Run statewide in the cloud.

- **Benefit:** no change to the plan or to the handoff decisions. Test years stay 2024 and 2025.
- **Benefit:** statewide has about 4.5 times the fire events (1,664 against 370) and far more contrast between places.
- **Benefit:** a statewide fleet can move between regions. That may show a staging gain that one region can't.
- **Evidence against:** more events alone did not raise the score in our test (finding 4).
- **Evidence against:** fires of 10 acres or more are hard to predict with either label. The satellite label is mostly such fires.
- **Risk:** the cloud run is not set up. If the statewide result is as weak as the pilot, we learn it near the November 25 gate, with little time left.
- **Effort:** 3 to 5 days for stage 2 features, the cloud setup and the statewide run.

## Comparison

| | Option 1A | Option 1B | Option 1C | Option 2 |
|---|---|---|---|---|
| New source | Recorded wildfires as label | Plus recent incidents | Lightning, holidays, power lines | None |
| Evidence that it helps | Strong, measured | Not tested | Partial, small numbers | Weak |
| New download | No | Yes, unchecked | Yes, unchecked | No |
| One label source | Yes | No | Yes | Yes |
| Test years | 2019 to 2020 | 2024 to 2025 | Unchanged | 2024 to 2025 |
| Test fire events (pilot) | 725 | Unknown | Unchanged | 59 |
| Effort | About 2 days | 3 to 4 days or more | 1 hour to 4 days each | 3 to 5 days |
| Main risk | Older test years | Source quality | Data access | Same weak result, late |

## Recommendation

Choose **Option 1A**. Add public holidays from 1C at once, because they cost an hour. Decide on lightning after a half-day check of data access.

Reasons:

1. It is the only option with measured evidence.
2. It needs no new download and keeps one label source.
3. It makes the results measurable: 725 test fire events, not 59.
4. It takes about 2 days and leaves time for the statewide run after it.

Be clear about what it will and will not deliver:

- **It will** give a forecast that the team can defend: ROC AUC near 0.82, with half of all fires in the top 10% of cells.
- **It will** show that staging adds coverage, with intervals narrow enough to trust.
- **It will probably not** show that daily restaging clearly beats one good seasonal plan. Finding 4 says the forecast is mostly a map.

That last point can be the project's main finding, stated plainly: *in summer, where engines wait matters more than which day they move, and a perfect forecast would be worth about 7 more fires in 100.* It is a different message from the proposal. It is supported by the data.

Option 2 remains possible after 1A. The statewide run can use either label.

## What the team must confirm

1. Option 1A, another version of option 1, or option 2.
2. If 1A: accept test years 2019 and 2020.
3. If 1A: accept that the satellite label moves to the validation section of the report.
4. Who checks access to lightning data, if the team wants 1C.

## Questions for office hours (November 20)

1. Is a recorded-wildfire label with test years 2019 to 2020 acceptable, given that the record ends in 2020?
2. Is "a good seasonal plan captures most of the value, and daily restaging adds little in summer" an acceptable main finding?
3. Does the teaching team expect a statewide result, or is one region with a full backtest enough?

## Where each number comes from

| Numbers | Script | Table in `outputs/tables/` |
|---|---|---|
| Satellite-label backtest (finding 2) | `src/11_stage_and_backtest.py` | `backtest_pilot_satellite.csv`, `backtest_vs_map_pilot_satellite.csv` |
| Coverage (finding 1) | `src/10_build_coverage.py` | `coverage_summary_pilot.csv` |
| Forecast scores on the satellite label | `src/09_train_model.py` | `model_metrics_pilot_satellite.csv` |
| Label comparison (findings 3 and 4) | `src/experiments/exp01_recorded_label.py` | `experiment_label_forecast_pilot.csv` |
| Station reach by fire cause | `src/experiments/exp01_recorded_label.py` | `experiment_label_reach_pilot.csv` |
| Recorded-wildfire staging replay | `src/experiments/exp01_recorded_label.py` | `experiment_label_staging_pilot.csv` |

The same-day weather check was a one-off and is not in a committed table.

Limits of the experiment: the LightGBM settings were fixed and not tuned for each label, and it covers one region.
