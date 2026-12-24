# What this file is

- This file lays out a proposed architecture for creating a model that predicts if a flight will have a delayed arrival.
- This file includes a diagram of what the flow of our experiments for testing out different models.

# What Models are we testing?

## Baseline Model

- The baseline model that we are going to use is a logistic regression algorithm

- A logisitc regression model uses an error based approach in which we use binary cross-entropy loss and error to train the model to make better predicitions.
  - Hyperparameters: # training iterations, learning rate, regularization constant, convergance limit

## Models to experiment - Gradient Boosted Decision Trees

1. XGBoost (Extreme Gradient Boosting)
   - Optimized form of gradient boosting: each new tree follows the **gradient** of the loss, with **regularization** to prevent overfitting.
   - Builds trees _level by level_
2. LightGBM (Light Gradient Boosting Model)
   - Grows trees _leaf-wise_ so it is lighter on compute

**Not included:** Random Forest (MOD-4) and AdaBoost (MOD-5) were in the original plan but were never trained, so we make no claim about how they would score. The paper compares a linear baseline with two gradient boosting libraries.

## What features are we using?

Only columns known at booking time are model inputs. The full column-by-column decision (kept, filter-only, dropped, and why) is in [data-dictionary.md](data-dictionary.md).

- **Carrier and route:** `Reporting_Airline`, `Origin`, `Dest`, `OriginState`, `DestState`, `OriginCityMarketID`, `DestCityMarketID`
- **Schedule:** `DepTimeBlk`, `ArrTimeBlk` (time of day, PRE-3), `CRSElapsedTime`, `Distance`. `CRSDepTime`/`CRSArrTime` are read but are not model inputs.
- **Calendar:** `DayOfWeek`, `DayofMonth`, `Month` (paper phase only). The course models use 13 features without it, because their validation and test months never appear in training (PRE-2). The paper's models use 14 features. `Year` is never a model input (see [Paper phase](#paper-phase)).
- **Target:** `ArrDel15`
- **Derived, for the ablation:** historical late rate (computed from train months only), days to nearest US holiday, historical weather delay rate (computed from the training months)

## How each model encodes features

Both models get the **same features**; only the encoding differs, because the models use their inputs differently. The per-column plan is in the encoding columns of [data-dictionary.md](data-dictionary.md).

- **Where it happens:** in each model script, not in `preprocess.py`. The processed files hold raw values. Logistic regression uses a scikit-learn `Pipeline` + `ColumnTransformer`; XGBoost uses `encode()` in `src/ensemble/xgboost_model.py` (pandas `category` columns).
- **Fit on train only:** every encoder and scaler is fit on the training split, then applied unchanged to validation and test. Fitting on all the data would let validation/test values shape the encoding (leakage). For pandas categories this means validation and test are re-coded to **train's** category list (`pd.Categorical(..., categories=train[col].cat.categories)`); otherwise each file numbers its categories differently and the same code means a different airport.
- **Logistic regression** learns one weight per input column:
  - Categorical columns → one-hot (`OneHotEncoder(handle_unknown="ignore")`), so each category gets its own weight. Integer codes would force a straight-line effect — e.g. late rate rises through the day and falls after 20:00 (July 2025), which one weight on a 0–18 code cannot fit.
  - Numeric columns → standardized (`StandardScaler`), so the solver converges and regularization treats features on a comparable scale.
- **Gradient boosting** splits numeric columns on thresholds ("Distance ≤ 800") and categorical columns into groups ("Origin in {ATL, ORD, ...}"):
  - No scaling needed: a threshold split puts the same flights on each side whatever the units.
  - Numeric columns (`CRSElapsedTime`, `Distance`, `DayofMonth`, `DayOfWeek`) → as-is.
  - All categorical columns, **including the time blocks** (`DepTimeBlk`, `ArrTimeBlk`) → pandas `category` with the library's native categorical support (`enable_categorical=True` in XGBoost). City market IDs are stored as integers but are labels, not quantities, so they are converted to `category` too.
  - **Change from the original plan (MOD-2):** the time blocks were planned as ordinal codes 0–18, so one split could express "departures after 15:00". MOD-2 kept them as categories for a simpler encoding; a category split can still group adjacent blocks, but has to learn their order from the data. EXP-9 tests whether ordinal codes do better.
  - Native categorical splits avoid one-hot encoding, which for ~1,500 category columns × 5.1M rows would need ~60 GB in memory and could only split off one category at a time.
- **`Month` (paper phase):** one-hot for logistic regression, integer as-is for the tree models. No sin/cos encoding: one-hot already gives logistic regression a separate weight per month, while a sin/cos pair allows only one smooth peak per year and delays peak in both summer and December (it explains 52% of the month-to-month variation in late rate for Jul 2024 – Jun 2025 and 8% for Jul 2025 – Jun 2026; `notebooks/PRE_9_Monthly_late_rates.py`). Trees can split the integer wherever they need to. A month missing from a short window becomes an all-zero one-hot row for logistic regression; a tree treats it like the nearest month number it was trained on.
- **Unseen categories** in validation/test (PRE-6, course split): logistic regression ignores them (all-zero one-hot row). For XGBoost, re-coding to train's category list turns an unseen value into a missing value, which follows each split's learned default branch, so the row is predicted from its other features (checked in MOD-2). The re-coding is required: XGBoost 3.4 rejects a category label it did not see in training. Validation has none; test has 51/48 rows (EVAL-4).

## How are we using our training / validation / testing splits

We are going to use Out-of-Time sampling for our training // validation // testing splits

The project has two phases. Their results use different months, so they are never compared as if they were the same experiment.

### Course phase (done)

- Training Split: July 2025 - March 2026
- Validation Split: April 2026
- Testing Split: May 2026 - June 2026 (scored once, EVAL-4)

### Paper phase

The paper asks how much training history works best (the research questions are in [OPEN-ISSUES.md](../OPEN-ISSUES.md)). One fixed split cannot answer that: the best window could be luck on those months, and choosing it on the test months would use them up. So the paper has two stages.

| Stage | Scored months | Used for |
| ----- | ------------- | -------- |
| 1. Rolling evaluation | September 2025 - August 2026, one at a time (12 rounds) | Comparing training windows and answering RQ1 to RQ4 |
| 2. Final test | September - October 2026, scored once (EVAL-8) | Checking the chosen window on months nothing was decided on |

**How one round works:** train a new model on the window, validate on the next month (early stopping and threshold only), then score the month after that. Move everything forward one month and repeat. The result for a window is the mean and std of its 12 monthly scores.

| Window | First round trains on | Last round trains on |
| ------ | --------------------- | -------------------- |
| 3 months | May 2025 - July 2025 | April 2026 - June 2026 |
| 6 months | February 2025 - July 2025 | January 2026 - June 2026 |
| 9 months | November 2024 - July 2025 | October 2025 - June 2026 |
| 12 months | August 2024 - July 2025 | July 2025 - June 2026 |
| 18 months | February 2024 - July 2025 | January 2025 - June 2026 |
| 24 months | August 2023 - July 2025 | July 2024 - June 2026 |
| 36 months | August 2022 - July 2025 | July 2023 - June 2026 |
| **Validate (all windows)** | **August 2025** | **July 2026** |
| **Score (all windows)** | **September 2025** | **August 2026** |

- **Scored months are chosen first, start months follow.** Every window is scored on the same 12 months, and within a round every window ends in the same month, so only the length changes.
- **Why these 12 months:** they are one full year, so each calendar month counts once, and they end right before the final test.
- **Seeds (EVAL-6):** 42, 2026, and 115 for XGBoost and LightGBM. Logistic regression uses one, because its solver gives the same result for every seed.
- **Two standard deviations:** the month std (average the seeds within each month, then std over the 12 months) is the ± in the results. The seed std (average the 12 months within each seed, then std over the 3 seeds) is the noise a difference has to beat.
- **Choosing the best window:** the highest mean lift, for each algorithm separately. Windows are compared on the same months, with a bootstrap over days. If the difference is within noise, it is reported as a tie.
- **Final test:** each algorithm trains on its best window ending July 2026 with that window's settings, validates on August 2026, and is scored on September and October 2026.

**Tuning (MOD-6, EXP-6):** one search per algorithm and window length, so 3 algorithms × 7 windows = 21 searches. Each window length keeps its own best settings, and those are reused in all 12 rounds.

- **Months:** train on the window ending July 2025 and validate on August 2025, so no scored month is used. The course settings are not reused, because they were chosen on April 2026, which is a scored month.
- **Why per window:** settings tuned on one length could make that length look best. Tuning in every round as well would take 252 searches, about 8 days nonstop.
- **XGBoost and LightGBM:** hyperopt, 50 trials per search, maximizing validation PR-AUC as in the course phase.
- **Logistic regression:** only `C` is tuned, so about 8 fixed values replace the 50 trials.
- **Early stopping:** on validation log loss with a patience of 100 rounds (50 in the course phase), in tuning and in every round. Retraining MOD-2 on the course split, patience 50 / 100 / 200 kept 345 / 447 / 583 trees and scored a validation PR-AUC of 0.3317 / 0.3321 / 0.3325. This was one XGBoost model on one month; LightGBM was not checked.
- **Why log loss and not PR-AUC:** compared on 13 runs (windows of 3 to 35 months, two seasons, no scored month), choosing the tree count on one month and measuring PR-AUC on the next. Nine runs were within 0.0002. In the other four, stopping on PR-AUC scored 0.003 to 0.011 lower. Results are in [findings.md](../findings.md).

**`Month` and `Year`:** `Month` is in every paper model. Without it, a long window mixes several Januaries and Julys and cannot tell them apart, so a drop at 36 months could come from missing season information instead of old data. EXP-3 measures its effect by running XGBoost without `Month` on all 7 windows. `Year` is left out because its values do not recur, and because it would let the model separate old data from new, which is the effect RQ2 and RQ3 measure.

**Prediction for logistic regression (EXP-15), recorded 2026-12-23 before its rolling run:** 12 months gives the highest mean PR-AUC lift. It covers every season once without learning from older delay patterns that may no longer hold.

- Already seen at that point: the tuning scores on Aug 2025, where 18 months was highest (validation PR-AUC 0.3704) and 12 months was third (0.3688), and test runs of the pipeline on the 3-month window. No longer window had been scored on Sep 2025 – Aug 2026.

**Recency vs. quantity (RQ3):** a longer window adds more data and older data at the same time, so RQ3 changes one at a time.

- Recency (EXP-11): the same number of rows from months 1-12, 13-24, and 25-36 before validation. Each block is a full year, so only the age differs.
- Quantity (EXP-13): 33%, 67%, and 100% of the rows from the same 36 months.
- The two effects are comparable because 33% of 36 months is about as many rows as one 12-month block. RQ3 compares the loss from using the oldest block instead of the most recent one with the loss from cutting 100% to 33%.
- All RQ3 runs use XGBoost with the 36-month settings from MOD-6, so only the data changes. They let the 100% run be reused from EXP-12, and if they favor anything it is the larger training set, which works against the RQ3 hypothesis.

**Experiment tracking:** every run is logged to Weights & Biases and also saved locally, so a dropped connection loses nothing. Tags: `paper`; the stage (`tuning`, `rolling`, `final-test`); the research questions the run answers (`RQ1` to `RQ4`, more than one if shared); the algorithm; `window-12`; `score-2025-09`; `seed-42`; and `with-month` or `no-month`.

**Reported for every window:** mean and std of PR-AUC, PR-AUC lift, log loss, Brier score, precision, recall, F1, and training time.

**Limitations to state in the paper:**

- Windows under 12 months do not contain every month of the year, so part of any gain up to 12 months can come from covering more seasons. Windows of 3, 6, and 9 months never contain the calendar month being scored; 12 and 18 months contain it once, 24 months twice, and 36 months three times.
- Tuning uses a single validation month, August 2025. The patience of 100 was checked on April 2026, a scored month, but the difference it makes there is below 0.001 PR-AUC.
- April to June 2026 were already scored in the course phase. They are used here to compare windows, not as a clean test.
- The final test is only two months.
- Lift can be at most 1 ÷ late rate, so it moves with each month's late rate. Raw PR-AUC and the late rate are reported next to it.

**Team hypothesis for the final test, recorded before it is scored:** precision is lower on test than on validation, and recall is higher, because August is busier than September and October (2025 late rate 22.6% vs. 18.5%; 2024: 23.5% vs. 14.3%).

- **Evidence so far:** in EVAL-4 the late rate changed in the other direction (0.202 to 0.2355). XGBoost precision followed it (0.297 to 0.346), but recall barely moved (0.647 to 0.628).

## How are we going to evaluate our model?

### Metrics

1. Precision
2. Recall
3. F1-Score
4. Precision-Recall Area Under the Curve
5. Log loss
6. Brier score and Brier skill score (EVAL-7): whether the probabilities are the right size, not only in the right order. Reported only; not used for tuning, early stopping, or the threshold
