"""
MOD-6 and EXP-6: Tuning for the research paper
Finds the best settings for each algorithm and window, trained on months up to Jul 2025 and validated on Aug 2025

Run from the project root:
    caffeinate -i uv run python -m src.tuning
"""

import time
import warnings

from sklearn.exceptions import ConvergenceWarning

from src.evaluation import SEEDS, compute_loss, evaluate, validation_summary
from src.rolling_evaluation import (FIT, SETTINGS, TARGET, WINDOWS, load_months, log_round_safely, round_months,
                                    run_in_process, save_result)

# EXP-6: from a very strong penalty to almost none; 1.0 is the course setting
C_VALUES = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1.0, 100.0] 

def load_tuning_data(window):
    # same training and validation months as the first round, but its scored month is never loaded
    training_m, validation_m, _ = round_months("2025-09", window)
    training, validation = load_months(training_m), load_months([validation_m])
    training_y, validation_y = training.pop(TARGET), validation.pop(TARGET)
    return training, training_y, validation, validation_y

def try_settings(algorithm, data, hyperparams):
    training, training_y, validation, validation_y = data

    start = time.perf_counter()
    model, iterations = FIT[algorithm](training, training_y, validation, validation_y, hyperparams, SEEDS[0])
    train_seconds = round(time.perf_counter() - start, 1)

    validation_metrics = evaluate(validation_y, model.predict_proba(validation)[:, 1])

    return {
        "hyperparams": hyperparams,
        "iterations": iterations,
        "train_seconds": train_seconds,
        "train": compute_loss(training_y, model.predict_proba(training)[:, 1]),
        "validation": validation_summary(validation_metrics, validation_y.mean()),
    }

def tune_logistic_regression(window):
    # load the tuning data
    data = load_tuning_data(window)

    # try each value in C-VALUES
    res = []
    for c in C_VALUES:
        # record whether the solver converged on this C
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = try_settings("logistic_regression", data, {"C": c})
        result["converged"] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        res.append(result)

    # find the best C keyed on PR-AUC
    best = max(res, key=lambda result: result["validation"]["pr_auc"])
    return res, best

def log_tries(algorithm, window, tries):
    # one W&B run per try; a W&B problem never stops the tuning
    training_m, validation_m, _ = round_months("2025-09", window)
    tags = ["paper", "tuning", "RQ1", "EXP-6", algorithm.replace("_", "-"), f"window-{window}", "with-month"]

    for result in tries:
        name = f"EXP-6-{algorithm}-window{window}-C{result['hyperparams']['C']:g}"
        log_round_safely({"run": name, "algorithm": algorithm, "window": window,
                          "train_months": [training_m[0], training_m[-1]], "validation_month": validation_m, **result}, tags)

def tune_all_windows(algorithm):
    if algorithm != "logistic_regression":
        raise ValueError(f"tuning for {algorithm} is not written yet (MOD-6)")

    overall_results = {}
    best_results = {}

    # loop over every window
    for w in WINDOWS:
        # tune in a separate process, so the memory is freed before the next window
        res, best = run_in_process(tune_logistic_regression, w)
        overall_results[w] = res
        best_results[w] = best["hyperparams"]

        # save every result after each window, so a crash does not lose the finished ones
        save_result(overall_results, SETTINGS / f"{algorithm}-all-tries.json")
        log_tries(algorithm, w, res)
        print(f"window {w}: best {best['hyperparams']}, validation PR-AUC {best['validation']['pr_auc']:.4f}")

    # the pipeline treats this file as final, so write it once, when all windows are done
    save_result(best_results, SETTINGS / f"{algorithm}.json")

if __name__ == "__main__":
    tune_all_windows("logistic_regression")
