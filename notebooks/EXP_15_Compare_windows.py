# EXP-12, EXP-14, EXP-15: compare the training windows of one algorithm month by month. Read-only: writes nothing.
# The interval resamples the 12 months, a quick check. Ties are decided by the bootstrap over days (EVAL-10's method).
# Run from the project root after its rolling evaluation: uv run python notebooks/EXP_15_Compare_windows.py logistic_regression
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.evaluation import SEEDS
from src.rolling_evaluation import FIT, SCORED_MONTHS, WINDOWS, result_path

if len(sys.argv) != 2 or sys.argv[1] not in FIT:
    raise SystemExit(f"give one algorithm: {', '.join(FIT)}")
algorithm = sys.argv[1]
seeds = SEEDS[:1] if algorithm == "logistic_regression" else SEEDS

rows = []
for window in WINDOWS:
    for month in SCORED_MONTHS:
        for seed in seeds:
            scored = json.loads(Path(result_path(algorithm, month, window, seed)).read_text())["scored"]
            rows.append({"window": window, "month": month, **{k: scored[k] for k in
                         ("pr_auc_over_floor", "pr_auc", "brier_skill", "log_loss", "f1")}})
scores = pd.DataFrame(rows).groupby(["window", "month"]).mean()   # average the seeds inside each month

lift = scores["pr_auc_over_floor"].unstack("window")
print("Lift per scored month\n", lift.round(3).to_string())
print("\nMean over the 12 months\n", scores.groupby("window").mean().round(4).to_string())
print("\nMonths each window was best:", lift.idxmax(axis=1).value_counts().sort_index().to_dict())

# the same 12 months for both windows, so busy and quiet months cancel out
best = lift.mean().idxmax()
picks = np.random.default_rng(0).integers(0, len(lift), (20_000, len(lift)))
print(f"\nHighest mean: {best} months. Its lead over each other window:")
for window in WINDOWS:
    if window != best:
        lead = (lift[best] - lift[window]).to_numpy()
        low, high = np.quantile(lead[picks].mean(axis=1), [0.025, 0.975])
        print(f"  {window:>2} months: {lead.mean():+.4f}, ahead in {(lead > 0).sum()} of {len(lead)}, 95% interval {low:+.4f} to {high:+.4f}")
