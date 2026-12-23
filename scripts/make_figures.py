import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROCESSED = Path("data/processed")
EVAL4_PATH = Path("reports/final/eval4_metrics.json")
DEP_BLOCK_PATH = Path("reports/eval5/eval5_groups_DepTimeBlk.csv")
OUT_ROOT = Path("reports/presentation/figures")
REPORTS = Path("reports")
PAPER_PROCESSED = Path("data/processed_paper")

# each experiment changes one thing about a reference model: (label, its metrics file, reference metrics file, colour key)
ABLATIONS = [
    ("+ late-rate feature\n(logistic regression)", "logistic_regression/exp4", "logistic_regression/mod1", "MOD-1"),
    ("+ late-rate feature\n(XGBoost)", "xgboost/exp4", "xgboost/mod2", "MOD-2"),
    ("+ Apr–Jun 2025\n(XGBoost - 12 training months)", "xgboost/exp2_aprjun", "xgboost/mod2", "MOD-2"),
    ("+ Jul 2024–Jun 2025\n(XGBoost - 21 training months)", "xgboost/exp2", "xgboost/mod2", "MOD-2"),
    ("LightGBM instead\nof XGBoost", "lightgbm/mod3", "xgboost/mod2", "MOD-3"),
]

# one colour per model on every figure (Okabe-Ito, colour-blind safe)
COLORS = {"No-skill": "#8C8C8C", "MOD-1": "#E69F00", "MOD-2": "#0072B2", "MOD-3": "#009E73"}
LABELS = {"No-skill": "No-skill", "MOD-1": "Logistic\nregression", "MOD-2": "XGBoost\n(final)",
          "MOD-3": "LightGBM\n(reference)"}
SPLIT_COLORS = {"train": "#0072B2", "val": "#E69F00", "test": "#CC79A7"}
TEXT = "#222222"

STYLES = {
    "slides": {
        "size": (10, 5.6), "ext": "png", "dpi": 200,
        "rc": {"font.family": ["Tahoma", "DejaVu Sans"], "font.size": 16, "axes.titlesize": 22,
               "axes.labelsize": 18, "xtick.labelsize": 15, "ytick.labelsize": 15,
               "legend.fontsize": 15, "lines.linewidth": 2.5},
        "titles": True, "bar_label": 14,
    },
    "ieee": {
        "size": (3.5, 2.4), "ext": "pdf", "dpi": 600,
        "rc": {"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
               "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
               "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.1},
        "titles": False, "bar_label": 6,
    },
}


def base_rc():
    return {"axes.edgecolor": TEXT, "axes.labelcolor": TEXT, "text.color": TEXT,
            "xtick.color": TEXT, "ytick.color": TEXT, "axes.spines.top": False,
            "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
            "savefig.facecolor": "white"}


def save(fig, style, name):
    folder = OUT_ROOT / style
    folder.mkdir(parents=True, exist_ok=True)
    cfg = STYLES[style]
    path = folder / f"{name}.{cfg['ext']}"
    fig.savefig(path, dpi=cfg["dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def monthly_late_rates():
    rows = []
    for split in ["train", "val", "test"]:
        df = pd.read_parquet(PROCESSED / f"{split}.parquet", columns=["FlightDate", "ArrDel15"])
        month = df["FlightDate"].dt.to_period("M")
        grouped = df.groupby(month)["ArrDel15"].agg(["mean", "size"]).reset_index()
        grouped["split"] = split
        rows.append(grouped)
    out = pd.concat(rows, ignore_index=True).rename(columns={"FlightDate": "month", "mean": "late_rate",
                                                             "size": "flights"})
    return out.sort_values("month").reset_index(drop=True)


def late_rate_by_month(style):
    cfg = STYLES[style]
    data = monthly_late_rates()
    overall = (data["late_rate"] * data["flights"]).sum() / data["flights"].sum()

    fig, ax = plt.subplots(figsize=cfg["size"])
    x = range(len(data))
    ax.bar(x, data["late_rate"], color=[SPLIT_COLORS[s] for s in data["split"]], width=0.75)
    overall_line = ax.axhline(overall, color=TEXT, linestyle="--", linewidth=1.2 if style == "ieee" else 2,
                              zorder=0)
    for i, rate in zip(x, data["late_rate"]):
        # inside the bar top, so the dashed average line never crosses a label
        ax.text(i, rate - 0.006, f"{rate:.0%}", ha="center", va="top", color="white",
                fontsize=cfg["bar_label"] - 1)

    ax.set_xticks(list(x))
    ax.set_xticklabels([m.strftime("%b\n%y") if style == "slides" else m.strftime("%b") for m in data["month"]])
    ax.set_ylabel("Flights arriving 15+ min late")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, data["late_rate"].max() * 1.35)

    handles = [plt.Rectangle((0, 0), 1, 1, color=SPLIT_COLORS[s]) for s in SPLIT_COLORS] + [overall_line]
    ax.legend(handles, ["Train (Jul–Mar)", "Validation (Apr)", "Test (May–Jun)", f"All months ({overall:.0%})"],
              frameon=False, loc="upper left", ncol=2)
    if cfg["titles"]:
        ax.set_title("About 1 in 5 flights is late, and the rate shifts by month", loc="left")
    save(fig, style, "late_rate_by_month")


def paper_monthly_late_rates():
    files = sorted(PAPER_PROCESSED.glob("*.parquet"))
    expected = [str(month) for month in pd.period_range("2022-08", "2026-10", freq="M")]
    assert [file.stem for file in files] == expected, f"{PAPER_PROCESSED} does not hold exactly Aug 2022 - Oct 2026"

    rows = []
    for file in files:
        late = pd.read_parquet(file, columns=["ArrDel15"])["ArrDel15"]
        rows.append({"month": pd.Period(file.stem), "late_rate": late.mean(), "flights": len(late)})
    return pd.DataFrame(rows)


def paper_late_rate_by_month(style):
    cfg = STYLES[style]
    data = paper_monthly_late_rates()
    overall = (data["late_rate"] * data["flights"]).sum() / data["flights"].sum()

    # create the figure
    fig, ax = plt.subplots(figsize=cfg["size"])

    # convert the months to dates
    x = data['month'].dt.to_timestamp()

    # shade then draw the line on top
    ax.axvspan(pd.Timestamp("2025-08-16"), pd.Timestamp("2026-08-16"), color=SPLIT_COLORS["val"], alpha=0.25, linewidth=0, label="Scored months")
    ax.axvspan(pd.Timestamp("2026-08-16"), pd.Timestamp("2026-10-16"), color=SPLIT_COLORS["test"], alpha=0.35, linewidth=0, label="Final test")

    # draw the line with the late rate
    ax.plot(x, data["late_rate"], color=SPLIT_COLORS["train"], marker="o", markersize=2 if style == "ieee" else 5)

    # add the average line, above the shading and below the late rate
    ax.axhline(overall, color=TEXT, linestyle="--", linewidth=0.8 if style == "ieee" else 1.5, zorder=1.5,
               label=f"All months ({overall:.0%})")

    # label the x-axis every 6 months
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))

    # y-axis and legend
    ax.set_ylabel("Flights arriving 15+ min late")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, data["late_rate"].max() * 1.35)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    if cfg["titles"]:
        ax.set_title("Late flights peak every July and dip every fall", loc="left")
    save(fig, style, "paper_late_rate_by_month")

def headline_no_skill(style):
    cfg = STYLES[style]
    models = json.loads(EVAL4_PATH.read_text())["models"]
    names = ["No-skill", "MOD-1", "MOD-2", "MOD-3"]
    val = [1.0] + [models[n]["validation"]["pr_auc_over_floor"] for n in names[1:]]
    test = [1.0] + [models[n]["test"]["pr_auc_over_floor"] for n in names[1:]]

    fig, ax = plt.subplots(figsize=cfg["size"])
    width = 0.38
    for i, name in enumerate(names):
        color = COLORS[name]
        bars = [ax.bar(i - width / 2, val[i], width, color=color, alpha=0.45, hatch="//",
                       edgecolor=color, linewidth=0),
                ax.bar(i + width / 2, test[i], width, color=color)]
        for bar, value in zip(bars, [val[i], test[i]]):
            ax.bar_label(bar, labels=[f"{value:.2f}×"], padding=2, fontsize=cfg["bar_label"])

    ax.axhline(1.0, color=COLORS["No-skill"], linestyle="--", linewidth=1 if style == "ieee" else 2)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS[n] if style == "slides" else LABELS[n].replace("\n", " ").replace(" (", "\n(")
                        for n in names])
    ax.set_ylabel("PR-AUC ÷ late rate\n(× no-skill)")
    ax.set_ylim(0, max(val + test) * 1.35)

    legend = [plt.Rectangle((0, 0), 1, 1, facecolor="#BBBBBB", hatch="//", edgecolor="#777777"),
              plt.Rectangle((0, 0), 1, 1, facecolor="#555555")]
    ax.legend(legend, ["Validation (Apr 2026)", "Test (May–Jun 2026, scored once)"], frameon=False,
              loc="upper center", ncol=2 if style == "slides" else 1)
    if cfg["titles"]:
        ax.set_title("Tuned XGBoost beats the baseline on validation and on test", loc="left")
    save(fig, style, "headline_no_skill")


def dep_block_scores(style):
    cfg = STYLES[style]
    data = pd.read_csv(DEP_BLOCK_PATH)
    data = data[data["enough_flights"]].sort_values("group")
    overall = json.loads(EVAL4_PATH.read_text())["models"]["MOD-2"]["validation"]["pr_auc_over_floor"]

    size = cfg["size"] if style == "slides" else (3.5, 3.4)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=size, sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1], "hspace": 0.12})
    x = range(len(data))
    labels = [g.split("-")[0][:2] if g != "0001-0559" else "<6" for g in data["group"]]

    top.bar(x, data["pr_auc_over_floor"], color=COLORS["MOD-2"], width=0.75)
    top.axhline(1.0, color=COLORS["No-skill"], linestyle="--", linewidth=1 if style == "ieee" else 2)
    top.axhline(overall, color=TEXT, linestyle=":", linewidth=1 if style == "ieee" else 2)
    top.text(len(data) - 0.5, overall, f"all flights {overall:.2f}×", ha="right", va="bottom",
             fontsize=cfg["bar_label"])
    top.set_ylabel("× no-skill")
    top.set_ylim(0, data["pr_auc_over_floor"].max() * 1.12)

    bottom.bar(x, data["late_rate"], color=COLORS["No-skill"], width=0.75)
    bottom.set_ylabel("Late rate")
    bottom.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    bottom.set_xticks(list(x))
    bottom.set_xticklabels(labels)
    bottom.set_xlabel("Scheduled departure hour (local)")

    if cfg["titles"]:
        top.set_title("Early flights are ranked best, evening flights worst (validation)", loc="left")
    save(fig, style, "dep_block_scores")


def validation_pr_auc(name):
    return json.loads((REPORTS / f"{name}_metrics.json").read_text())["validation"]["pr_auc"]


def ablations(style):
    cfg = STYLES[style]
    labels = [a[0] for a in ABLATIONS]
    deltas = [validation_pr_auc(run) - validation_pr_auc(ref) for _, run, ref, _ in ABLATIONS]
    colors = [COLORS[c] for *_, c in ABLATIONS]

    size = cfg["size"] if style == "slides" else (3.5, 2.6)
    fig, ax = plt.subplots(figsize=size)
    y = list(range(len(ABLATIONS)))[::-1]
    ax.axvline(0, color=TEXT, linewidth=1 if style == "ieee" else 1.5, zorder=1)
    bars = ax.barh(y, deltas, color=colors, height=0.6, zorder=2)
    ax.bar_label(bars, labels=[f"{d:+.4f}" for d in deltas], padding=4, fontsize=cfg["bar_label"])

    if style == "ieee":
        labels = [l.replace("\n", " ") for l in labels]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(min(y) - 0.6, max(y) + 1.1)
    limit = max(abs(d) for d in deltas) * 1.45
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("Change in validation PR-AUC vs. the model it modifies")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if cfg["titles"]:
        ax.set_title("Only the linear model gained; nothing improved XGBoost", loc="left")
    save(fig, style, "ablations")


def box(ax, x, y, w, h, text, face, fs, text_color=TEXT):
    # rounded box centred on (x, y); returns its edges so arrows can start/end on them
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                                   boxstyle="round,pad=0,rounding_size=0.12",
                                                   facecolor=face, edgecolor=TEXT, linewidth=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=text_color)
    return {"left": x - w / 2, "right": x + w / 2, "top": y + h / 2, "bottom": y - h / 2}


def arrow(ax, start, end, lw, **kwargs):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "color": TEXT, "lw": lw, "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 18 if lw > 1.5 else 8, **kwargs})


def pipeline_diagram(style):
    slides = style == "slides"
    fs = 17 if slides else 7
    lw = 2.2 if slides else 0.9
    # full slide width for slides; full two-column page width (figure*) for the IEEE paper
    fig, ax = plt.subplots(figsize=(13, 4.0) if slides else (7.16, 2.2))
    ax.set_xlim(0, 14)
    ax.set_ylim(0.1, 4.4)
    ax.axis("off")

    prep = "#E6E6E6"
    mid_y, w, h = 2.55, 1.65, 1.5

    # 1-4: data preparation, gray
    bts = box(ax, 0.9, mid_y, w, h, "BTS\nflights\nJul 2025 –\nJun 2026", prep, fs - 1)
    clean = box(ax, 2.95, mid_y, w, h, "Clean &\nfilter", prep, fs)
    split = box(ax, 5.0, mid_y, w, h, "Split by\ndate\n\n", prep, fs)
    feats = box(ax, 7.05, mid_y, w, h, "13\nbooking-\ntime\nfeatures", prep, fs - 1)

    # mini split bar inside the split box, widths proportional to rows (5.11M / 0.59M / 1.20M), same colours as slide 9
    rows = {"train": 5_105_534, "val": 591_206, "test": 1_199_540}
    bar_w = w - 0.3
    left = split["left"] + 0.15
    for name, n in rows.items():
        seg = bar_w * n / sum(rows.values())
        ax.add_patch(matplotlib.patches.Rectangle((left, split["bottom"] + 0.2), seg, 0.28, facecolor=SPLIT_COLORS[name], edgecolor="white", linewidth=0.8))
        left += seg

    for a, b in [(bts, clean), (clean, split), (split, feats)]:
        arrow(ax, (a["right"], mid_y), (b["left"], mid_y), lw)

    # 5: the three models, stacked, in their figure colours
    mx, mw, mh = 10.0, 2.9, 0.78
    models = [("Logistic regression (baseline)" if not slides else "Logistic regression\n(baseline)", "MOD-1", TEXT, 3.5),
              ("XGBoost", "MOD-2", "white", 2.55),
              ("LightGBM", "MOD-3", "white", 1.6)]
    model_boxes = []
    for label, key, color, y in models:
        b = box(ax, mx, y, mw, mh, label, COLORS[key], fs - 2, color)
        model_boxes.append((b, y))
        arrow(ax, (feats["right"], mid_y), (b["left"], y), lw)

    # tuning loop under the models: validation is reused many times
    lowest = model_boxes[-1][0]
    arrow(ax, (lowest["right"] - 0.5, lowest["bottom"]), (lowest["left"] + 0.5, lowest["bottom"]), lw,
          connectionstyle="arc3,rad=-0.3")
    ax.text(mx, lowest["bottom"] - 0.5, "Tune on validation (Apr)", ha="center", va="top", fontsize=fs - 2)
    ax.text(mx, lowest["bottom"] - 1.0, "Choose threshold: max F1", ha="center", va="top", fontsize=fs - 2)

    # dashed line: everything left of it saw only train + validation
    line_x = 12.05
    ax.plot([line_x, line_x], [0.3, 4.35], color=TEXT, linestyle="--", linewidth=lw * 0.7)
    ax.text(line_x - 0.12, 4.35, "train + validation only", ha="right", va="top", fontsize=fs - 3, color="#555555")
    ax.text(line_x + 0.12, 4.35, "held out", ha="left", va="top", fontsize=fs - 3, color="#555555")

    # 6: test, scored once, in the test split's colour
    test = box(ax, 13.15, mid_y, 1.4, h, "Test\nscored\nonce", SPLIT_COLORS["test"], fs - 1, "white")
    # each model lands on its own spot so the three arrowheads don't pile up
    for (b, y), land in zip(model_boxes, [mid_y + 0.45, mid_y, mid_y - 0.45]):
        arrow(ax, (b["right"], y), (test["left"], land), lw)

    save(fig, style, "pipeline")


def late_rate_diagram(style):
    # EXP-4 in four steps, top to bottom, sized for the left half of a slide
    slides = style == "slides"
    fs = 17 if slides else 7
    lw = 2.2 if slides else 0.9
    fig, ax = plt.subplots(figsize=(5.5, 6.5) if slides else (3.5, 3.6))
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 8)
    ax.axis("off")

    w, h, gap = 5.0, 1.45, 0.55
    steps = [
        ("Training data\n(Jul 2025 – Mar 2026)", SPLIT_COLORS["train"], "white"),
        ("Group by\nOrigin × DepTimeBlk", "#E6E6E6", TEXT),
        ("Smoothed late rate\n5-fold out-of-fold", "#E6E6E6", TEXT),
        ("Add as a feature", "#E6E6E6", TEXT),
    ]
    boxes = []
    for i, (text, face, color) in enumerate(steps):
        y = 8 - h / 2 - 0.1 - i * (h + gap)
        boxes.append(box(ax, 3, y, w, h, text, face, fs, color))
    for upper, lower in zip(boxes, boxes[1:]):
        arrow(ax, (3, upper["bottom"]), (3, lower["top"]), lw)

    save(fig, style, "late_rate_diagram")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--style", choices=["slides", "ieee", "both"], default="slides")
    parser.add_argument("--paper", action="store_true", help="only the research paper's figures")
    args = parser.parse_args()

    for style in (["slides", "ieee"] if args.style == "both" else [args.style]):
        with plt.rc_context({**base_rc(), **STYLES[style]["rc"]}):
            if args.paper:
                paper_late_rate_by_month(style=style)
                continue
            late_rate_by_month(style)
            headline_no_skill(style)
            dep_block_scores(style)
            ablations(style)
            pipeline_diagram(style)
            late_rate_diagram(style)


if __name__ == "__main__":
    main()
