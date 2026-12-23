# Tests for scripts/preprocess_paper.py (PRE-9). They build small tables, so they do not need the data folder.
# Run from the project root: uv run pytest
import sys
from pathlib import Path

import pandas as pd
import pytest

# scripts/ is not a package, so add it to the path the way running a script does
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import preprocess_paper
from preprocess import EXPECTED_COLS, find_files
from preprocess_paper import check_month
from utils import COLS

# one usable flight, with the raw columns preprocess.py reads
FLIGHT = {
    "FlightDate": "2023-05-01", "Month": 5, "DayofMonth": 1, "DayOfWeek": 1, "Reporting_Airline": "AA",
    "Origin": "DFW", "Dest": "ORD", "CRSDepTime": 900, "CRSArrTime": 1130, "CRSElapsedTime": 150.0,
    "Distance": 802.0, "DepTimeBlk": "0900-0959", "ArrTimeBlk": "1100-1159", "OriginState": "TX",
    "DestState": "IL", "OriginCityMarketID": 30194, "DestCityMarketID": 30977, "ArrDel15": 0.0,
    "Cancelled": 0.0, "Diverted": 0.0,
}


def raw_flights(*changes):
    # one row per dictionary of changes to FLIGHT
    return pd.DataFrame([{**FLIGHT, **change} for change in changes])[COLS]


@pytest.fixture
def month_df():
    # a cleaned month that passes every check
    df = raw_flights({}, {"FlightDate": "2023-05-31", "DayofMonth": 31, "ArrDel15": 1.0})[EXPECTED_COLS]
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    return df


def test_good_month_passes(month_df):
    check_month(month_df, "2023-05")


def test_empty_month_fails(month_df):
    with pytest.raises(AssertionError, match="no rows"):
        check_month(month_df.iloc[:0], "2023-05")


def test_missing_column_fails(month_df):
    with pytest.raises(AssertionError, match="columns do not match"):
        check_month(month_df.drop(columns="Month"), "2023-05")


def test_null_fails(month_df):
    month_df.loc[0, "Distance"] = None
    with pytest.raises(AssertionError, match="nulls found"):
        check_month(month_df, "2023-05")


def test_label_other_than_0_or_1_fails(month_df):
    month_df.loc[0, "ArrDel15"] = 2
    with pytest.raises(AssertionError, match="not all 0 or 1"):
        check_month(month_df, "2023-05")


# 2024-05 has the same Month value as the data, so only FlightDate can catch it
@pytest.mark.parametrize("file_month", ["2023-06", "2024-05"])
def test_wrong_month_or_year_fails(month_df, file_month):
    with pytest.raises(AssertionError, match="another month"):
        check_month(month_df, file_month)


def test_one_flight_from_another_month_fails(month_df):
    month_df.loc[1, "FlightDate"] = pd.Timestamp("2023-06-01")
    with pytest.raises(AssertionError, match="another month"):
        check_month(month_df, "2023-05")


@pytest.fixture
def paper_folders(tmp_path, monkeypatch):
    # two raw months in a temporary folder: 2023-05 (not a course month) and 2024-07 (a course month)
    raw = tmp_path / "raw"
    raw.mkdir()
    raw_flights(
        {"FlightDate": "2023-05-09", "DayofMonth": 9, "Origin": "DJT"},
        {"Dest": "DJT"},
        {"Cancelled": 1.0, "ArrDel15": None},
        {"Diverted": 1.0, "ArrDel15": None},
        {"CRSElapsedTime": -5.0},
    ).to_csv(raw / "2023-05-flight-data.csv", index=False)
    raw_flights({"FlightDate": "2024-07-01", "Month": 7}).to_csv(raw / "2024-07-flight-data.csv", index=False)

    out = tmp_path / "processed_paper"
    monkeypatch.setattr(preprocess_paper, "PAPER", {"raw": [(str(raw), "*-flight-data.csv")], "files": 2})
    monkeypatch.setattr(preprocess_paper, "OUT", out)
    monkeypatch.setattr(preprocess_paper, "EXPECTED_MONTHS", ["2023-05", "2024-07"], raising=False)
    return out


def test_main_saves_one_cleaned_file_per_month(paper_folders, monkeypatch):
    monkeypatch.setattr(preprocess_paper, "COURSE_ROWS", 1)
    preprocess_paper.main()

    assert sorted(file.name for file in paper_folders.iterdir()) == ["2023-05.parquet", "2024-07.parquet"]
    may = pd.read_parquet(paper_folders / "2023-05.parquet")
    assert list(may.columns) == EXPECTED_COLS
    # the cancelled, diverted, and bad elapsed time flights are gone, and the rest are in date order
    assert may["FlightDate"].dt.day.tolist() == [1, 9]
    # DJT is the new code for PBI, in both airport columns
    assert may["Origin"].tolist() == ["DFW", "PBI"]
    assert may["Dest"].tolist() == ["PBI", "ORD"]


def test_main_stops_when_course_rows_change(paper_folders, monkeypatch):
    monkeypatch.setattr(preprocess_paper, "COURSE_ROWS", 2)
    with pytest.raises(AssertionError, match="Course months have 1 rows, expected 2"):
        preprocess_paper.main()


def test_find_files_stops_when_a_month_is_missing(paper_folders):
    with pytest.raises(AssertionError, match="Expected 3 monthly files, found 2"):
        find_files({**preprocess_paper.PAPER, "files": 3})
