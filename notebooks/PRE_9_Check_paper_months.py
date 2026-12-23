# PRE-9: data quality of the paper's 51 months (Aug 2022 - Oct 2026). Read-only: writes nothing.
# Needs the raw csv files and data/processed_paper (uv run python scripts/preprocess_paper.py).
# Run from the project root: uv run python notebooks/PRE_9_Check_paper_months.py
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

# the same per-month checks EXP-2 ran on its new months
from EXP_2_Check_new_months import COLS, check_month, get_header

RAW_FOLDERS = ["data/raw_2022", "data/raw_2024", "data/raw", "data/raw_2026"]
REFERENCE_FILE = Path("data/raw/2025-07-flight-data.csv")
PROCESSED = Path("data/processed_paper")
MONTHS = [str(month) for month in pd.period_range("2022-08", "2026-10", freq="M")]
# same airport (BTS airport ID 14027), new code from Aug 2026; must match RENAMED_AIRPORTS in scripts/preprocess_paper.py
RENAMED_AIRPORTS = {"DJT": "PBI"}


def check_file(file, reference_header, reference_dtypes):
    # one month: the quality checks, flights per airline, and the airports in use
    month, summary, out_of_range, kept = check_month(file, reference_header, reference_dtypes)
    kept[["Origin", "Dest"]] = kept[["Origin", "Dest"]].replace(RENAMED_AIRPORTS)

    # the saved file must match every value of every flight from the raw csv
    saved = pd.read_parquet(PROCESSED / f"{month}.parquet")
    kept["FlightDate"] = pd.to_datetime(kept["FlightDate"])
    expected = kept.sort_values("FlightDate", kind="stable")
    same_shape = list(saved.columns) == list(expected.columns) and len(saved) == len(expected)
    summary["saved file same"] = same_shape and all(
        bool((saved[col].to_numpy() == expected[col].to_numpy()).all()) for col in saved.columns
    )

    airports = set(kept["Origin"].unique()) | set(kept["Dest"].unique())
    return month, summary, out_of_range, kept["Reporting_Airline"].value_counts(), airports


def airlines_with_gaps(flights_per_month):
    # one row per airline that is missing from at least one month
    rows = {}
    for airline, counts in flights_per_month.iterrows():
        present = [month for month in MONTHS if counts[month] > 0]
        if len(present) < len(MONTHS):
            rows[airline] = {"first month": present[0], "last month": present[-1], "months": len(present),
                             "flights in last month": counts[present[-1]]}
    return pd.DataFrame(rows).T


def main():
    files = sorted((file for folder in RAW_FOLDERS for file in Path(folder).glob("*-flight-data.csv")),
                   key=lambda file: file.name)
    assert [file.name[:7] for file in files] == MONTHS, "The raw folders do not hold exactly the paper's 51 months"

    reference_header = get_header(REFERENCE_FILE)
    reference_dtypes = pd.read_csv(REFERENCE_FILE, usecols=COLS, engine="pyarrow").dtypes

    # 4 at a time, because each month is read into memory
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(check_file, files, [reference_header] * len(files), [reference_dtypes] * len(files)))

    summary = pd.DataFrame({month: row for month, row, *_ in results}).T
    out_of_range = pd.DataFrame({month: row for month, _, row, *_ in results})
    airlines = pd.DataFrame({month: row for month, _, _, row, _ in results}).fillna(0).astype(int)
    airports = {month: row for month, *_, row in results}

    print("Per month (nulls are counted after the cancelled/diverted filter):")
    print(summary.to_string())
    print(f"\nTotal kept rows: {summary['kept rows'].sum():,}")

    print("\nOut-of-range rows over all months, after the filter and before cleaning:")
    print(out_of_range.sum(axis=1).to_string())

    print("\nAirlines missing from at least one month:")
    print(airlines_with_gaps(airlines).to_string())

    ever, always = set.union(*airports.values()), set.intersection(*airports.values())
    print(f"\nAirports: {len(ever)} appear at least once, {len(always)} appear in every month")
    first, last = airports[MONTHS[0]], airports[MONTHS[-1]]
    print(f"In {MONTHS[0]} but not in {MONTHS[-1]}: {', '.join(sorted(first - last))}")
    print(f"In {MONTHS[-1]} but not in {MONTHS[0]}: {', '.join(sorted(last - first))}")


if __name__ == "__main__":
    main()
