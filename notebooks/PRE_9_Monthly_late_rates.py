# PRE-9 / EXP-3: how the late rate changes by month, Jul 2024 - Jun 2026. Read-only.
# Uses only the 24 months already downloaded for the course phase, nothing from the paper's validation or test months.
# Run from the project root: uv run python notebooks/PRE_9_Monthly_late_rates.py
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ["ArrDel15", "Cancelled", "Diverted", "CRSElapsedTime"]
YEARS = {"Jul 2024 - Jun 2025": "data/raw_2024", "Jul 2025 - Jun 2026": "data/raw"}

def month_counts(path):
    # same filter and cleaning rule as scripts/preprocess.py
    df = pd.read_csv(path, usecols=COLS, engine="pyarrow")
    df = df.loc[df["ArrDel15"].notna() & (df["Cancelled"] == 0) & (df["Diverted"] == 0) & (df["CRSElapsedTime"] > 0)]
    return {"month": int(path.name[5:7]), "flights": len(df), "late": int(df["ArrDel15"].sum())}

def load_year(folder, pool):
    files = sorted(Path(folder).glob("*-flight-data.csv"))
    assert len(files) == 12, f"Expected 12 monthly files in {folder}, found {len(files)}"
    year = pd.DataFrame(pool.map(month_counts, files)).set_index("month")
    year["rate"] = year["late"] / year["flights"]
    return year

def pooled_rate(year, months):
    # late rate over all flights in these months, not the average of the monthly rates
    return year.loc[months, "late"].sum() / year.loc[months, "flights"].sum()

def one_cycle_r2(rates):
    # share of the month-to-month variation that one sin/cos pair can explain
    angle = 2 * np.pi * rates.index.to_numpy() / 12
    X = np.column_stack([np.ones(len(rates)), np.sin(angle), np.cos(angle)])
    fitted = X @ np.linalg.lstsq(X, rates.to_numpy(), rcond=None)[0]
    return 1 - ((rates - fitted) ** 2).sum() / ((rates - rates.mean()) ** 2).sum()

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        first, second = [load_year(folder, pool) for folder in YEARS.values()]

    print(pd.DataFrame({"first year": first["rate"], "second year": second["rate"]}).round(3).to_string())

    for name, year in zip(YEARS, (first, second)):
        print(f"\n{name}: {year['flights'].sum():,} flights, late rate {pooled_rate(year, list(year.index)):.3f}")
        print(f"  Jul-Aug {pooled_rate(year, [7, 8]):.3f}, Sep-Oct {pooled_rate(year, [9, 10]):.3f}")
        print(f"  one sin/cos pair explains {one_cycle_r2(year['rate']):.0%} of the monthly variation")

    # does last year's same month predict this year's month better than last year's average?
    same_month = (second["rate"] - first["rate"]).abs().mean()
    average = (second["rate"] - pooled_rate(first, list(first.index))).abs().mean()
    print(f"\nMean error predicting the second year: same month {same_month:.3f}, yearly average {average:.3f}")

if __name__ == "__main__":
    main()
