"""
Python Script that has utility functions for the project proposal
"""

from pathlib import Path
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd

MAPPING = {
    0: "July 2025",
    1: "August 2025",
    2: "September 2025",
    3: "October 2025",
    4: "November 2025",
    5: "December 2025",
    6: "January 2026",
    7: "February 2026",
    8: "March 2026",
    9: "April 2026",
    10: "May 2026",
    11: "June 2026",
}

COLS = ["FlightDate","Month","DayofMonth","DayOfWeek","Reporting_Airline",
        "Origin","Dest","CRSDepTime","CRSArrTime","CRSElapsedTime",
        "Distance","DepTimeBlk","ArrTimeBlk","OriginState","DestState",
        "OriginCityMarketID","DestCityMarketID","ArrDel15","Cancelled","Diverted"]


PATH_TO_PARQUET = Path("data/processed")

def memory_check(path):
    df = pd.read_csv(path, usecols=COLS)
    mb = df.memory_usage(deep=True).sum() / 1e6

    print(f"File on disk: {os.path.getsize(path)/1e6:.0f} MB")
    print(f"Rows: {len(df):,}")
    print(f"In memory ({len(COLS)} cols): {mb:.0f} MB")
    print(f"Estimated full year: {mb*12/1000:.2f} GB")


def find_raw_instances():
    total_flights_per_month = []
    total_flights = 0
    for f in sorted(Path("data/raw").glob("*-flight-data.csv")):
        n = len(pd.read_csv(f, usecols=["Year"]))
        total_flights_per_month.append(n)
        total_flights += n

    return (total_flights_per_month, total_flights)

def find_usable_instances():
    monthly_total_usable_instances = []
    monthly_total_usable_late_instances = []
    total_usable_instances = 0
    total_usable_late_instances = 0

    for f in sorted(Path("data/raw").glob("*-flight-data.csv")):
        df = pd.read_csv(f, usecols=["Cancelled", "Diverted", "ArrDel15"])
        usable = df[(df.Cancelled == 0) & (df.Diverted == 0) & df.ArrDel15.notna()]
        n_usable = len(usable)
        n_late = int(usable.ArrDel15.sum())
        monthly_total_usable_instances.append(n_usable)
        monthly_total_usable_late_instances.append(n_late)
        total_usable_instances += n_usable
        total_usable_late_instances += n_late

    return (monthly_total_usable_instances, monthly_total_usable_late_instances,
            total_usable_instances, total_usable_late_instances)

def report_totals():
    total_flights_per_month, total_flights = find_raw_instances()
    (monthly_total_usable_instances, monthly_total_usable_late_instances,
     total_usable_instances, total_usable_late_instances) = find_usable_instances()

    print(f'{"Month":<16}{"Total Flights":>15}{"Usable":>15}{"Usable Late":>15}{"Late %":>10}')
    print("-" * 71)

    for index, month in MAPPING.items():
        print(f'{month:<16}{total_flights_per_month[index]:>15,}'
              f'{monthly_total_usable_instances[index]:>15,}'
              f'{monthly_total_usable_late_instances[index]:>15,}'
              f'{monthly_total_usable_late_instances[index] / monthly_total_usable_instances[index]:>10.1%}')

    print("-" * 71)
    print(f'{"TOTAL":<16}{total_flights:>15,}'
          f'{total_usable_instances:>15,}'
          f'{total_usable_late_instances:>15,}'
          f'{total_usable_late_instances / total_usable_instances:>10.1%}')


def plot_imbalance():
    # be able to plot the dataset showing the flight imbalances per split and for the whole dataset
    train = pd.read_parquet(PATH_TO_PARQUET / "train.parquet", columns=["ArrDel15"])
    val = pd.read_parquet(PATH_TO_PARQUET / "val.parquet", columns=["ArrDel15"])
    test = pd.read_parquet(PATH_TO_PARQUET / "test.parquet", columns=["ArrDel15"])

    splits = [("train", train), ("validation", val), ("test", test)]

    rows = []

    # find the usable instances for the splits and also for the total
    for label, s in splits:
        n_usable = len(s)
        n_late = int(s.ArrDel15.sum())
        rows.append({
            "split": label,
            "usable": n_usable,
            "late": n_late,
            "percent_late": n_late / n_usable
        })

    # totals
    total_instances = 0
    total_late = 0
    for d in rows:
        total_instances += d["usable"]
        total_late += d["late"]

    # ploting
    rows.append({"split": "total", "usable": total_instances, "late": total_late,
                 "percent_late": total_late / total_instances})

    labels = [r["split"] for r in rows]
    late = [r["late"] for r in rows]
    on_time = [r["usable"] - r["late"] for r in rows]

    # slide-sized: half a 16:9 slide, so fonts are large enough to read from the back of the room
    with plt.rc_context({"font.size": 16, "axes.titlesize": 20, "axes.labelsize": 18,
                         "xtick.labelsize": 17, "ytick.labelsize": 15, "legend.fontsize": 15}):
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(labels, on_time, color="#8C8C8C", label="On time")
        ax.bar(labels, late, bottom=on_time, color="#0072B2", label="Late (15+ min)")

        tallest = max(r["usable"] for r in rows)
        for i, r in enumerate(rows):
            ax.text(i, on_time[i] / 2, f"{on_time[i]:,}", ha="center", va="center", color="white", fontsize=14)
            if late[i] > 0.05 * tallest:
                # the late segment is tall enough to hold its count
                ax.text(i, on_time[i] + late[i] / 2, f"{late[i]:,}", ha="center", va="center", color="white",
                        fontsize=14)
                ax.text(i, r["usable"], f"{r['percent_late']:.1%} late", ha="center", va="bottom")
            else:
                # too thin (validation, test): put the count in the label above the bar, in the late colour
                ax.text(i, r["usable"], f"{late[i]:,} late\n({r['percent_late']:.1%})", ha="center",
                        va="bottom", color="#0072B2", fontsize=14)

        ax.set_ylabel("Flights")
        ax.set_ylim(0, tallest * 1.12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:.0f}M"))
        ax.set_title("About 1 in 5 flights is late in every split", loc="left")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

        out = Path("reports/presentation/figures/slides/class_imbalance.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote {out}")


def main():
    report_totals()
    memory_check(path="data/raw/2025-07-flight-data.csv")
    plot_imbalance()


if __name__ == "__main__":
    main()