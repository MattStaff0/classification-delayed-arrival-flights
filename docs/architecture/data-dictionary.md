# Data Dictionary

> **AI-assistance notice:** This document was written with help from an AI
> assistant (Claude, via Claude Code). The research questions, the choices
> between approaches, and the conclusions are the team's. The assistant reformatted
> and edited the text, proposed some methods and checks (for example, the
> test-set freeze), and formatted the tables.
> Every number comes from a committed results file or W&B run named
> next to it. The team reviewed the content and is responsible for it. It is
> acknowledged here per the course's AI-use policy.

**What this file describes**:

- Every column in the BTS Reporting Carrier On-Time Performance data (109 columns, definitions in `docs/readme.html`) and what we do with it: model feature, target, split key, filter-only, or dropped.
- The exact columns extracted into `data/processed` for training, validation, and testing.
- The reason each column is kept or dropped, so the feature set can be reviewed for data leakage. The rule: a model feature must be known **at booking time**.

**Status:** Confirmed by the team (PRE-1, 2026-10-11). Rows marked _pending_ depend on another open issue.

## Model Features

The processed files hold these columns as raw values. Encoding and scaling happen in the **model pipeline**, fit on the training split only — see "How each model encodes features" in [architecture-design.md](architecture-design.md). The two encoding columns are the plan for each model; a `—` means the column is not a model input.

| Column               | Description                                    | Type                    | Known at booking? | Logistic regression encoding | Gradient boosting encoding | Status / Notes                                                                                                                                                                                                     |
| -------------------- | ---------------------------------------------- | ----------------------- | ----------------- | ---------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `DayofMonth`         | Day of month (1–31)                            | integer                 | yes               | one-hot                      | integer as-is              | Confirmed                                                                                                                                                                                                          |
| `DayOfWeek`          | Day of week (1 = Monday … 7 = Sunday)          | categorical (integer)   | yes               | one-hot                      | integer as-is              | Confirmed                                                                                                                                                                                                          |
| `Reporting_Airline`  | Unique carrier code                            | categorical             | yes               | one-hot                      | native categorical         | Confirmed                                                                                                                                                                                                          |
| `Origin`             | Origin airport code                            | categorical             | yes               | one-hot                      | native categorical         | Confirmed. Unseen airports in val/test: see PRE-6.                                                                                                                                                                 |
| `Dest`               | Destination airport code                       | categorical             | yes               | one-hot                      | native categorical         | Confirmed. Unseen airports in val/test: see PRE-6.                                                                                                                                                                 |
| `CRSDepTime`         | Scheduled departure time (local, hhmm)         | integer (hhmm)          | yes               | —                            | —                          | **Not a model input** (PRE-3): `DepTimeBlk` carries the same hour. Kept in the processed files for error analysis.                                                                                                 |
| `CRSArrTime`         | Scheduled arrival time (local, hhmm)           | integer (hhmm)          | yes               | —                            | —                          | **Not a model input** (PRE-3): `ArrTimeBlk` carries the same hour. Kept in the processed files for error analysis.                                                                                                 |
| `CRSElapsedTime`     | Scheduled elapsed time of flight (minutes)     | numeric                 | yes               | standardize                  | as-is                      | Confirmed. Use this for duration; red-eyes make `CRSArrTime − CRSDepTime` wrong.                                                                                                                                   |
| `Distance`           | Distance between airports (miles)              | numeric                 | yes               | standardize                  | as-is                      | Confirmed                                                                                                                                                                                                          |
| `Month`              | Month (1–12)                                   | categorical (integer)   | yes               | one-hot (paper only)         | integer as-is (paper only) | **Not a model input** on the course split (PRE-2): validation (Apr) and test (May–Jun) months never appear in train (Jul–Mar). **Model input in every paper model**, so long windows can tell seasons apart; EXP-3 measures its effect by leaving it out of XGBoost. |
| `DepTimeBlk`         | Scheduled departure hour block                 | categorical (19 values) | yes               | one-hot                      | native categorical (MOD-2) | Confirmed as the time-of-day feature (PRE-3). One overnight block `0001-0559` plus hourly blocks; matches the hour of `CRSDepTime` on every July 2025 row. Strings are zero-padded, so sorted order is time order. |
| `ArrTimeBlk`         | Scheduled arrival hour block                   | categorical (19 values) | yes               | one-hot                      | native categorical (MOD-2) | Confirmed as the time-of-day feature (PRE-3). Same as `DepTimeBlk`, for arrival.                                                                                                                                   |
| `OriginState`        | Origin airport state code                      | categorical             | yes               | one-hot                      | native categorical         | Confirmed. Coarser geography; helps when an airport is rare or unseen in train (PRE-6).                                                                                                                            |
| `DestState`          | Destination airport state code                 | categorical             | yes               | one-hot                      | native categorical         | Confirmed. Same as `OriginState`.                                                                                                                                                                                  |
| `OriginCityMarketID` | DOT city market ID (groups airports in a city) | categorical (integer)   | yes               | one-hot                      | native categorical         | Confirmed. 322 city markets vs 345 airports in July 2025. An ID, not a quantity — never use it as a number.                                                                                                        |
| `DestCityMarketID`   | DOT city market ID for the destination         | categorical (integer)   | yes               | one-hot                      | native categorical         | Confirmed. Same as `OriginCityMarketID`.                                                                                                                                                                           |

## Target

| Column     | Description                                           | Type | Notes                                    |
| ---------- | ----------------------------------------------------- | ---- | ---------------------------------------- |
| `ArrDel15` | Arrival delay indicator, 15 minutes or more (1 = Yes) | 0/1  | Null for cancelled and diverted flights. |

## Split Key

| Column       | Description              | Notes                                                                                                                                                                                |
| ------------ | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `FlightDate` | Flight date (yyyy-mm-dd) | Assigns each row to a split. Course: train 2025-07 – 2026-03, validation 2026-04, test 2026-05 – 2026-06. Paper: assigns each row to a month; which months are train, validation, and scored changes every round (see [architecture-design.md](architecture-design.md)). Kept in processed files for splitting and error analysis; **never a model input**. |

## Filter-Only Columns

These are read during preprocessing to apply the instance definition, then dropped. They must stay in the read list or the filter cannot run.

| Column      | Description                          | Filter rule                      | Why                                                                                                      |
| ----------- | ------------------------------------ | -------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `Cancelled` | Cancelled flight indicator (1 = Yes) | keep rows where `Cancelled == 0` | Instance definition: we model completed, non-diverted flights. `ArrDel15` is null for these rows anyway. |
| `Diverted`  | Diverted flight indicator (1 = Yes)  | keep rows where `Diverted == 0`  | Same as above.                                                                                           |
| `ArrDel15`  | (target)                             | keep rows where not null         | A row without a label cannot be trained or scored.                                                       |

## Data Quality (PRE-4)

Measured on the 12 course months (Jul 2025 – Jun 2026) **after** the instance filter, with `notebooks/PRE_4_Measure_NaN_counts.py`.

| Check | What was checked | Result | Action in preprocessing |
| ----- | ---------------- | ------ | ----------------------- |
| Missing values | Nulls in all 20 columns in `COLS` | 2 rows, both `CRSElapsedTime` (2026-03 train, 2026-06 test). Every other column is complete. | Drop (rule below) |
| Out-of-range | Day/weekday ranges, valid hhmm times, valid time blocks, `CRSElapsedTime > 0`, `Distance > 0`, `Origin != Dest`, `ArrDel15` in {0, 1} | 1 row: `CRSElapsedTime = −60` (2025-11, OO 3574 DTW → LEX, scheduled to arrive before it departs). All other rules: 0. | Drop (rule below) |
| Duplicates | Same flight twice, keyed on `FlightDate` + `Reporting_Airline` + `Flight_Number_Reporting_Airline` + `Origin` | 0 | None |

**Cleaning rule:** keep rows where `CRSElapsedTime > 0`. This one rule removes all 3 bad rows (a null fails the comparison too).

**Rows after cleaning (course split):**

| Split | Months | Rows |
| ----- | ------ | ---- |
| Train | 2025-07 – 2026-03 | 5,105,534 |
| Validation | 2026-04 | 591,206 |
| Test | 2026-05 – 2026-06 | 1,199,540 |
| **Total** | | **6,896,280** (proposal: 6,896,283; −3 from the cleaning rule) |

**Takeaways for the report:**

- The data is almost complete: 3 bad rows out of 6.9M (0.00004%). No imputation is needed, so the model pipeline has no imputer.
- `isna()` alone would have missed the `−60` row; it only shows up in the range checks.
- Flight number alone does not identify a flight: date + carrier + flight number flags 100,654 "duplicates" in July 2025 alone, all of them multi-leg flights (e.g. AA 9 DFW → ABQ, then ABQ → DFW). Adding `Origin` to the key brings that to 0.

## Processed Files (PRE-7)

Built by `uv run scripts/preprocess.py` (run from the project root, ~15 s). `data/` is gitignored, so rebuild the files with that command after cloning. With no arguments it builds the `base` dataset below; `--dataset fullyear` builds EXP-2's (see the end of this section).

| File | Months | Rows | Late rate |
| ---- | ------ | ---- | --------- |
| `data/processed/train.parquet` | 2025-07 – 2026-03 | 5,105,534 | 0.224 |
| `data/processed/val.parquet` | 2026-04 | 591,206 | 0.202 |
| `data/processed/test.parquet` | 2026-05 – 2026-06 | 1,199,540 | 0.236 |

Each file has the same 18 columns: `COLS` minus the filter-only `Cancelled` and `Diverted`. Rows are sorted by `FlightDate`.

| Stored type | Columns |
| ----------- | ------- |
| `datetime64[ms]` | `FlightDate` (milliseconds because Parquet has no seconds unit) |
| `category` | `Reporting_Airline`, `Origin`, `Dest`, `DepTimeBlk`, `ArrTimeBlk`, `OriginState`, `DestState` |
| `int64` | `Month`, `DayofMonth`, `DayOfWeek`, `CRSDepTime`, `CRSArrTime`, `OriginCityMarketID`, `DestCityMarketID` |
| `float64` | `CRSElapsedTime`, `Distance` |
| `int8` | `ArrDel15` (0/1) |

- **Raw values only.** No encoding or scaling is stored; each model applies its own, fit on train only (see the encoding columns above).
- **`category` is storage, not encoding.** Its internal integer codes are alphabetical and must never be used as numeric model inputs.
- **Category lists cover every month loaded, not just the split.** `convert_types` makes the `category` columns before splitting, so each split's list includes values that occur only in other splits. Train's `Origin` and `Dest` list CSG and LNS with 0 rows. Consequence: `encode()` (XGBoost) gives validation and test train's list, so test's CSG/LNS rows keep a valid `Origin`/`Dest` code (for a category with no training rows) instead of becoming missing. `OriginCityMarketID` / `DestCityMarketID` are stored as `int64` and only become categories in `encode()`, from train's values, so there test's unseen city markets do become missing. Checked in EXP-2 (`docs/findings.md`).
- **Unseen categories (PRE-6):** validation has none. Test has 51 origin / 48 destination rows from two airports with no flights in train (Jul 2025 – Mar 2026) that start service in June 2026: CSG (Delta, to/from ATL) and LNS (SkyWest, to/from ORD). CSG is a return, not new: it had 476 flights in Jul–Dec 2024 (469 by `9E`), which are in EXP-2's full-year train. LNS has no flights since Jul 2024.
- **Validation is less late than test** (0.202 vs 0.236). The threshold is chosen on validation, so it may under-flag delays on test; a limitation to state in the report.
- **Re-running overwrites the files of that dataset only.** The checks run before writing, so a failed run leaves the old files in place. Output is deterministic for the same raw data and split dates. Each dataset writes to its own folder, so building `fullyear` never touches `data/processed`.

### Full-year dataset (EXP-2)

Built by `uv run scripts/preprocess.py --dataset fullyear`. Reads the 12 months in `data/raw` plus Jul 2024 – Jun 2025 from `data/raw_2024` (downloaded with `uv run scripts/fetch_bts_data.py --start 2024-07 --end 2025-06 --out data/raw_2024`; checked with `notebooks/EXP_2_Check_new_months.py`). Same filter, cleaning rule, columns, types, and split dates as `base`; only train starts earlier. Used only by EXP-2: MOD-1/2/3 and EXP-4 stay on `data/processed`.

| File | Months | Rows | Late rate |
| ---- | ------ | ---- | --------- |
| `data/processed_fullyear/train.parquet` | 2024-07 – 2026-03 | 12,053,138 | 0.215 |
| `data/processed_fullyear/val.parquet` | 2026-04 | 591,206 | 0.202 |
| `data/processed_fullyear/test.parquet` | 2026-05 – 2026-06 | 1,199,540 | 0.236 |

- **Validation and test are the same rows and values as `data/processed`** (compared column by column). Train's rows from Jul 2025 on are identical to `data/processed/train.parquet`.
- **Only the category lists differ:** `Reporting_Airline`, `Origin`, and `Dest` list 4 more values (`9E`, ALW, ITH, VLD) because the 2024 months were loaded, so `DataFrame.equals` against `data/processed` is False. Scoring is unaffected (`encode()` uses train's list).
- **Values in train that `base` train has no rows for:** airline `9E` (97,482 rows, Jul–Dec 2024 only, absent from validation and test) and airports ALW, CSG, ITH, VLD (1,438 origin rows). Kept: dropping them would add a filter `base` does not have. `base` train already has the same situation with `HA` (Jul–Dec 2025 only).
- New months: 0 nulls, 0 out-of-range rows, 0 duplicates after the instance filter; the existing cleaning rule removes nothing from them.

### Apr–Jun 2025 dataset (EXP-2 run B)

Built by `uv run scripts/preprocess.py --dataset aprjun2025`. Reads the 12 months in `data/raw` plus only `2025-0[4-6]-flight-data.csv` from `data/raw_2024` (15 files). Used only by EXP-2 run B (and a possible EXP-3, since its train has every month value).

| File | Months | Rows | Late rate |
| ---- | ------ | ---- | --------- |
| `data/processed_aprjun2025/train.parquet` | 2025-04 – 2026-03 | 6,880,310 | 0.228 |
| `data/processed_aprjun2025/val.parquet` | 2026-04 | 591,206 | 0.202 |
| `data/processed_aprjun2025/test.parquet` | 2026-05 – 2026-06 | 1,199,540 | 0.236 |

- Validation and test are identical to `data/processed`, category lists included (`DataFrame.equals` True): Apr–Jun 2025 adds no airline or airport that `base` lacks.

**EXP-2 outcome:** neither extended dataset was adopted (`docs/findings.md`, EXP-2), so `data/processed` stayed the dataset for the course phase (PRE-8).

### Paper dataset (PRE-9)

Built by `uv run python scripts/preprocess_paper.py`. The paper's rolling evaluation needs many overlapping training windows, so the data is stored as **one cleaned file per month** (`data/processed_paper/YYYY-MM.parquet`) instead of one train/validation/test set. Same filter, cleaning rule, columns, and types as `base`, plus one airport rename (below).

| Months | Raw folder | Used for |
| ------ | ---------- | -------- |
| 2022-08 – 2024-06 (23) | `data/raw_2022` | training windows over 12 months |
| 2024-07 – 2025-06 (12) | `data/raw_2024` | training |
| 2025-07 – 2026-06 (12) | `data/raw` | training, validation, and scoring in the rolling evaluation |
| 2026-07 – 2026-08 (2) | `data/raw_2026` | validation, and the last scored month |
| 2026-09 – 2026-10 (2) | `data/raw_2026` | **final test only (EVAL-8)** |

**Rows and late rate per month:** 29,131,711 flights in total, late rate 0.215. The 12 scored months (Sep 2025 – Aug 2026) hold 6,895,981 flights, late rate 0.227.

| Month | 2022 | 2023 | 2024 | 2025 | 2026 |
| ----- | ---- | ---- | ---- | ---- | ---- |
| Jan | — | 527,197 (0.221) | 525,370 (0.241) | 522,269 (0.188) | 517,222 (0.208) |
| Feb | — | 492,747 (0.189) | 515,269 (0.159) | 496,476 (0.208) | 502,396 (0.198) |
| Mar | — | 571,532 (0.238) | 585,413 (0.208) | 592,301 (0.196) | 592,255 (0.243) |
| Apr | — | 550,249 (0.229) | 576,915 (0.191) | 577,730 (0.197) | 591,206 (0.202) |
| May | — | 575,429 (0.181) | 599,226 (0.264) | 597,574 (0.236) | 604,346 (0.214) |
| Jun | — | 562,804 (0.271) | 601,272 (0.249) | 599,472 (0.283) | 595,194 (0.257) |
| Jul | — | 585,058 (0.286) | 613,938 (0.296) | 612,811 (0.289) | 612,038 (0.283) |
| Aug | 573,619 (0.224) | 592,142 (0.217) | 604,303 (0.235) | 593,733 (0.226) | 594,207 (0.269) |
| Sep | 547,728 (0.166) | 560,887 (0.187) | 578,262 (0.155) | 558,328 (0.166) | 563,591 (0.229) |
| Oct | 566,490 (0.159) | 596,003 (0.156) | 608,514 (0.132) | 601,570 (0.203) | 618,874 (0.200) |
| Nov | 539,199 (0.190) | 562,413 (0.136) | 571,933 (0.147) | 555,295 (0.206) | — |
| Dec | 525,214 (0.271) | 566,941 (0.157) | 584,832 (0.212) | 571,924 (0.268) | — |

**Data quality** (`notebooks/PRE_9_Check_paper_months.py`, read-only): in all 51 months there are no duplicates, no flights from another month, and no out-of-range values except 7 flights with `CRSElapsedTime` missing or not above 0, which the cleaning rule drops (3 in the course months, 4 in the new ones). The 24 course months hold the same flights and values as `data/processed_fullyear`.

**Airport rename:** West Palm Beach changed its code from `PBI` to `DJT` in August 2026 (same BTS airport ID, 14027). `preprocess_paper.py` keeps `PBI`, so the models do not treat it as a new airport. It affects about 2,000 departures and 2,000 arrivals a month from August 2026. The course files end in June 2026, so they are not affected. No other airport changed code.

**Airlines that stop appearing** (the other 12 are in every month):

| Airline | First month | Last month |
| ------- | ----------- | ---------- |
| `QX`, `YV` | 2022-08 | 2022-12 |
| `9E` | 2022-08 | 2024-12 |
| `HA` | 2022-08 | 2025-12 |
| `NK` | 2022-08 | 2026-05 (304 flights that month) |

**Airports:** 379 appear at least once and 307 are in every month.

- **`data/raw` stays at 12 files.** The course datasets check for exactly that number.
- **`data/processed` is not overwritten.** EVAL-4 and EVAL-5 read it.
- **Category lists differ from file to file,** because each month lists only its own airports and airlines. Joining months with `pd.concat` turns those columns into text, which XGBoost does not accept as categories; use `union_categoricals`, then keep only the categories in that round's training months.

## Dropped Columns

| Group                      | Columns                                                                                                                                        | Reason                                                                                                                                      |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Unseen time values         | `Year`, `Quarter`                                                                                                                              | Course split: same problem as `Month` (train covers Q3, Q4, Q1; validation and test are entirely Q2). Paper: `Quarter` is a coarser copy of `Month`. `Year` values do not recur, and `Year` would let the model separate old data from new, which is the effect RQ2 and RQ3 measure. |
| Constant                   | `Flights`                                                                                                                                      | Always 1.0 (verified on all 631,428 July 2025 rows). Carries no information.                                                                |
| Redundant carrier IDs      | `DOT_ID_Reporting_Airline`, `IATA_CODE_Reporting_Airline`                                                                                      | Duplicates `Reporting_Airline`.                                                                                                             |
| Aircraft                   | `Tail_Number`                                                                                                                                  | Aircraft is assigned close to departure, not known at booking. 1,694 nulls in July 2025.                                                    |
| Flight number (raw)        | `Flight_Number_Reporting_Airline`                                                                                                              | Known at booking, but 22,001 carrier + flight-number combinations in July 2025 alone. Used only as a key for a derived feature (see below). |
| Redundant airport fields   | `OriginAirportID`, `OriginAirportSeqID`, `OriginCityName`, `OriginStateFips`, `OriginStateName`, `OriginWac`, and the matching `Dest*` columns | Duplicates `Origin` / `Dest` or the kept state / city-market columns.                                                                       |
| Redundant distance         | `DistanceGroup`                                                                                                                                | `Distance` in 250-mile bins.                                                                                                                |
| Post-departure (departure) | `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `DepartureDelayGroups`, `TaxiOut`, `WheelsOff`                                           | **Leakage** — only known after the flight departs. Departure delay is strongly tied to arrival delay.                                       |
| Post-departure (arrival)   | `WheelsOn`, `TaxiIn`, `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrivalDelayGroups`                                                           | **Leakage** — these are the outcome itself or computed from it.                                                                             |
| Actual flight times        | `ActualElapsedTime`, `AirTime`                                                                                                                 | **Leakage** — only known after the flight.                                                                                                  |
| Cancellation reason        | `CancellationCode`                                                                                                                             | Only exists for cancelled flights, which are filtered out.                                                                                  |
| Delay causes               | `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`                                                               | **Leakage** — only filled in for delayed flights, so they encode the label.                                                                 |
| Gate return                | `FirstDepTime`, `TotalAddGTime`, `LongestAddGTime`                                                                                             | **Leakage** — only known after the flight leaves the gate.                                                                                  |
| Diversion summary          | `DivAirportLandings`, `DivReachedDest`, `DivActualElapsedTime`, `DivArrDelay`, `DivDistance`                                                   | Only meaningful for diverted flights, which are filtered out.                                                                               |
| Diversion detail (×5)      | `Div1`–`Div5` × `Airport`, `AirportID`, `AirportSeqID`, `WheelsOn`, `TotalGTime`, `LongestGTime`, `WheelsOff`, `TailNum` (40 columns)          | Only meaningful for diverted flights, which are filtered out.                                                                               |

## Derived Features for the Ablation

These are not BTS columns. They are computed from the columns above and are candidates for the controlled comparison (model with vs. without them).

| Feature                    | Built from                                                                                                                             | Known at booking?                        | Leakage rule                                                                                                                                                                                                                                                                                            |
| -------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Historical late rate (`late_rate`, EXP-4) | `ArrDel15` grouped by `Origin` + `DepTimeBlk` (the proposal's "departure hour" is the BTS time block). Not yet tried: `Reporting_Airline` + `Flight_Number_Reporting_Airline` | yes (it is a past statistic) | Computed from **train months only**: rate = (late + α·p) / (flights + α), α = 20, p = late rate of the rows the counts came from. **Train rows:** out-of-fold, 5 folds (`KFold`, `shuffle=True`, `random_state=42`); counts and p from the other 4 folds, so a row's own label never enters its own value (leave-one-out is not used: it encodes the label backwards). **Validation/test rows:** counts and p from all of train. **Unseen keys** (no flights) get p by the formula; smoothing also pulls small keys toward p. Computed before encoding, on the raw columns. Code: `src/features/late_rate.py`; reasoning and checks in `docs/findings.md` (EXP-4). |
| Days to nearest US holiday | `FlightDate` and the federal holiday calendar                                                                                          | yes (holiday dates are fixed in advance) | No label involved, so no fit step. Train covers Independence Day through Presidents' Day; test covers Memorial Day and Juneteenth.                                                                                                                                                                      |
