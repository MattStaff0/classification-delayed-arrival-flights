"""
Preprocessing file for the research paper that will import from preprocess.py to use
the same preprocessing techniques as the original project
"""

# imports 
from pathlib import Path
import pandas as pd

from preprocess import (DATASET_PATH, EXPECTED_COLS, concatenate_data, convert_types, find_files, sort_by_flight_date)

# Pre-9: find the paper's 51 months, August 2022 - October 2026, saved as one cleaned file per month
PAPER = { 
    "raw": [
        ("data/raw_2022", DATASET_PATH), # Aug 2022 - Jun 2024, 23 files
        ("data/raw_2024", DATASET_PATH), # Jul 2024 - Jun 2025, 12 files
        ("data/raw", DATASET_PATH), # Jul 2025 - Jun 2026, 12 files
        ("data/raw_2026", DATASET_PATH), # Jul - Oct 2026, 4 files
    ],
    "files": 51,
}
OUT = Path("data/processed_paper")
COURSE_ROWS = 13_843_884
RENAMED_AIRPORTS = {"DJT": "PBI"}
EXPECTED_MONTHS = [str(month) for month in pd.period_range("2022-08", "2026-10", freq="M")]

def check_month(df, month):
    # month is the file name's 'YYYY-MM'
    # an empty table passes all our checks so our first check is to make sure it is not empty

    # assert the month is not empty
    assert len(df) > 0, f"{month}: no rows"

    # assert that our dataset has the expected columns that we need
    assert list(df.columns) == EXPECTED_COLS, f"{month}: columns do not match, got: {list(df.columns)}"

    # assert that there are no nulls 
    assert df.notna().all().all(), f"{month}: nulls found\n{df.isna().sum().to_string()}"

    # assert that our target is 0 or 1 only
    assert df["ArrDel15"].isin([0, 1]).all(), f"{month}: ArrDel15 is not all 0 or 1"

    # assert that the flight has the year and month the file name asserts
    assert (df['FlightDate'].dt.to_period("M") == pd.Period(month)).all(), f"{month}: has flights from another month -> {df["FlightDate"].head(5)}"

def main():
    # find all the files
    files = find_files(PAPER)
    print(f"{len(files)} files, {files[0].name} ... {files[-1].name} -> {OUT}")

    assert [file.name[0:7] for file in files] == EXPECTED_MONTHS, "The files are not exactly Aug 2022 - Oct 2026"
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}

    # loop over all the files that we have and run the checks on all of them
    for file in files: 
        # get the file name
        month = file.name[0:7]

        # make the df from the file name, convert the types, and sort the flights by date
        df = concatenate_data(files=[file])

        # put in the replaced airport names
        df[["Origin", "Dest"]] = df[["Origin", "Dest"]].replace(RENAMED_AIRPORTS)
        df = convert_types(df=df)
        df = sort_by_flight_date(df=df)

        # check the month 
        check_month(df=df, month=month)

        # get the total number of instances for this month
        rows[month] = len(df)

        # save the file to out with name 'YYYY-MM'.parquet
        df.to_parquet(OUT / f"{month}.parquet", engine="pyarrow", index=False)

    # adding up the months from 2024-07 to 2026-06 to ensure that preprocessing was done correctly
    check_rows = sum(count for month, count in rows.items() if "2024-07" <= month <= "2026-06")
    assert check_rows == COURSE_ROWS, f"Course months have {check_rows:,} rows, expected {COURSE_ROWS:,}"
    print(f'Saved {len(rows)} months, {sum(rows.values()):,} flights')

if __name__ == "__main__":
    main()