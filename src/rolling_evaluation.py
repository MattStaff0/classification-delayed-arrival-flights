"""
Eval-9: Rolling evaluations for the research paper.
Each round trains a new model on a window of months, picks the threshold on the next month and scores the month after that.

Run from the project root (settings come from tuning, reports/paper/tuning/<algorithm>.json):
    caffeinate -i uv run python -m src.rolling_evaluation --algorithm xgboost
    uv run python -m src.rolling_evaluation --algorithm xgboost --window 3 12 --seed 42
    uv run python -m src.rolling_evaluation --algorithm xgboost --no-month      # EXP-3
    uv run python -m src.rolling_evaluation --algorithm xgboost --summary       # only average the finished rounds

Finished rounds are skipped, so running the same command again continues a stopped run and retries failed rounds.
"""

import argparse
import json
import multiprocessing
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from src.baseline import logistic_regression
from src.ensemble import lightgbm_model, xgboost_model
from src.evaluation import SEEDS, compute_loss, evaluate, log_to_wandb, mean_and_std, score_at_threshold, validation_summary

TARGET = "ArrDel15"
PATIENCE = 100
WINDOWS = [3, 6, 9, 12, 18, 24, 36]
PROCESSED = Path("data/processed_paper")
TEXT_COLUMNS = ["Reporting_Airline", "Origin", "Dest", "DepTimeBlk", "ArrTimeBlk", "OriginState", "DestState"]
RESULTS = Path("reports/paper/rolling")
SETTINGS = Path("reports/paper/tuning")            # one file per algorithm, written by tuning (MOD-6)
PREDICTIONS = Path("data/predictions_paper")       # probability of every scored flight, for the bootstrap over days (EVAL-10)

# a round that fails is tried again, then skipped so it cannot stop the whole night
ATTEMPTS = 3
RETRY_WAIT = 30                 # seconds
ROUND_TIMEOUT = 3 * 60 * 60     # seconds; a round still running after this counts as failed
WANDB_TIMEOUT = 5 * 60

# Sep and Oct 2026 are the dedicated testing months that are held out
SCORED_MONTHS = [str(month) for month in pd.period_range("2025-09", "2026-08", freq='M')]

# Function that gets the needed months and divides them into training, validation, and scoring set. 
def round_months(scored, window):
    # the months of one round, as "YYYY-MM" text to match the file names in data/processed_paper
    if scored not in SCORED_MONTHS:
        raise ValueError(f"{scored} is not a scored month of the evaluation")
    if window not in WINDOWS:
        raise ValueError(f'{window} is not one of the papers windows')

    scored = pd.Period(scored, freq='M')
    validation = scored - 1
    last_train = scored - 2
    first_train = last_train - (window - 1)

    train = [str(month) for month in pd.period_range(first_train, last_train, freq='M')]
    return train, str(validation), str(scored)

# Function that loads in the needed months from our chosen window
def load_months(months):
    parts = [pd.read_parquet(PROCESSED / f"{month}.parquet") for month in months]

    # give every month the same category list
    for col in TEXT_COLUMNS:
        categories = sorted(set().union(*(part[col].cat.categories for part in parts)))
        for part in parts:
            part[col] = part[col].cat.set_categories(categories)

    return pd.concat(parts, ignore_index=True)

# The three model algorithms
def fit_xgboost(training, training_y, validation, validation_y, hyperparams, seed):
    fixed_params = {**xgboost_model.FIXED_PARAMS, "early_stopping_rounds": PATIENCE, "random_state": seed}
    model = xgboost_model.build_model(fixed_params, hyperparams)
    model.fit(training, training_y, eval_set=[(validation, validation_y)], verbose=False)
    return model, model.best_iteration + 1 # best iter starts from 0

def fit_lightgbm(training, training_y, validation, validation_y, hyperparams, seed):
    fixed_params = {**lightgbm_model.FIXED_PARAMS, "random_state": seed}
    model = lightgbm_model.build_model(fixed_params, hyperparams)
    model.fit(training, training_y, eval_X=(validation,), eval_y=(validation_y,), eval_metric=lightgbm_model.EVAL_METRIC, 
              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
    return model, model.best_iteration_ # best_iteration_ starts from 1

def fit_logistic_regression(training, training_y, validation, validation_y, hyperparams, seed):
    # no early stopping or randomness
    one_hot_cols = logistic_regression.ONE_HOT_COLUMNS + ["Month"]
    model = logistic_regression.build_pipeline(logistic_regression.SCALED_COLUMNS, one_hot_cols, hyperparams["C"])
    model.fit(training, training_y)
    return model, int(model.named_steps['model'].n_iter_[0])

FIT = {"xgboost": fit_xgboost, "lightgbm": fit_lightgbm, "logistic_regression": fit_logistic_regression}

def run_round(algorithm, scored, window, hyperparams, seed, use_month=True, predictions_path=None):
    # EXP-3 leaves Month out of XGBoost only
    if not (use_month or algorithm == "xgboost"):
        raise ValueError("only XGBoost is run without Month")

    training_m, validation_m, scored_m = round_months(scored, window)
    training = load_months(training_m)
    validation = load_months([validation_m])
    score = load_months([scored_m])
    training_y, validation_y, scoring_y = training.pop(TARGET), validation.pop(TARGET), score.pop(TARGET)
    scored_dates = score["FlightDate"]

    # recode to the train list
    if algorithm != "logistic_regression":
        features = xgboost_model.FEATURES + (['Month'] if use_month else [])
        _, score = xgboost_model.encode(training, score, features)
        training, validation = xgboost_model.encode(training, validation, features)

    # validation set decides when to stop adding trees
    start = time.perf_counter()
    model, iterations = FIT[algorithm](training, training_y, validation, validation_y, hyperparams, seed)
    train_seconds = round(time.perf_counter() - start, 1)

    # validation picks the threshold and then score on the scoring month
    validation_metrics = evaluate(validation_y, model.predict_proba(validation)[:, 1])
    scored_probabilities = model.predict_proba(score)[:, 1]

    if predictions_path is not None:
        save_predictions(scored_dates, scoring_y, scored_probabilities, predictions_path)

    return {
        "run": round_name(algorithm, scored_m, window, seed, use_month),
        "algorithm": algorithm,
        "window": window,
        "scored_month": scored_m,
        "seed": seed,
        "use_month": use_month,
        "train_months": [training_m[0], training_m[-1]],
        "hyperparams": hyperparams,
        "validation_month": validation_m,
        "train_rows": len(training),
        "iterations": iterations,
        "train_seconds": train_seconds,
        "train": compute_loss(training_y, model.predict_proba(training)[:,1]),
        "validation": validation_summary(validation_metrics, validation_y.mean()),
        "scored": score_at_threshold(scoring_y, scored_probabilities, validation_metrics["threshold"]),
    }

def round_name(algorithm, scored, window, seed, use_month=True):
    return f"{algorithm}-window{window}-{scored}-seed{seed}" + ("" if use_month else "-no-month")

def result_path(algorithm, scored, window, seed, use_month=True):
    return RESULTS / algorithm / f"{round_name(algorithm, scored, window, seed, use_month)}.json"

def predictions_path(algorithm, scored, window, seed, use_month=True):
    return PREDICTIONS / algorithm / f"{round_name(algorithm, scored, window, seed, use_month)}.parquet"

def save_result(result, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    # write to a .part file first, so a crash never leaves a half-written .json
    partial = Path(f"{path}.part")
    with open(partial, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(partial, path)
    print(f"Saved results to: {path}")

def save_predictions(dates, late, probabilities, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"FlightDate": dates, TARGET: late, "probability": probabilities})

    # same .part rule as save_result
    partial = Path(f"{path}.part")
    table.to_parquet(partial, engine="pyarrow", index=False)
    os.replace(partial, path)

def load_settings(algorithm):
    # {window: hyperparameters}; JSON keys are always text, so turn "12" back into 12
    path = SETTINGS / f"{algorithm}.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: tune {algorithm} first (MOD-6)")
    return {int(window): hyperparams for window, hyperparams in json.loads(path.read_text()).items()}

# Each round runs in its own process, so its memory is freed and a crash cannot take the whole run down
def send_result(connection, function, args):
    # runs inside the new process
    try:
        connection.send(("ok", function(*args)))
    except Exception as error:
        connection.send(("failed", f"{type(error).__name__}: {error}"))

def run_in_process(function, *args, timeout=None):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=send_result, args=(sender, function, args))
    process.start()
    sender.close()   # only the new process holds it now, so its death ends the wait below

    try:
        if not receiver.poll(timeout):
            raise RuntimeError(f"still running after {timeout} seconds")
        status, value = receiver.recv()
    except EOFError:
        process.join()
        raise RuntimeError(f"the process died, exit code {process.exitcode} (-9 usually means out of memory)") from None
    finally:
        process.kill()
        process.join()

    if status == "failed":
        raise RuntimeError(value)
    return value

def round_tags(result):
    # which research questions this round helps answer
    if not result["use_month"]:
        questions = ["RQ2"]
    else:
        questions = []
        if result["window"] == 12:
            questions.append("RQ1")   # EVAL-10 answers RQ1 with the 12-month window
        if result["algorithm"] == "xgboost":
            questions.append("RQ2")
            if result["window"] == 36:
                questions.append("RQ3")   # EXP-13 uses 36-month XGBoost as its 100% baseline
        questions.append("RQ4")

    return ["paper", "rolling", *questions, result["algorithm"].replace("_", "-"), f"window-{result['window']}",
            f"score-{result['scored_month']}", f"seed-{result['seed']}", "with-month" if result["use_month"] else "no-month"]

def log_round(result, offline, tags=None):
    # runs in its own process, so this setting only affects this one W&B run
    if offline:
        os.environ["WANDB_MODE"] = "offline"
    log_to_wandb(result, figures={}, tags=tags or round_tags(result))

def log_round_safely(result, tags=None):
    # tuning gives its own tags; a round's tags come from its result
    # the result is already saved, so a W&B problem must never fail the round
    for offline in (False, True):
        try:
            run_in_process(log_round, result, offline, tags, timeout=WANDB_TIMEOUT)
            if offline:
                note_problem(f"{result['run']}: logged to W&B offline, upload it with: uv run wandb sync")
            return
        except RuntimeError as error:
            print(f"W&B {'offline' if offline else 'online'} logging failed: {error}")
    note_problem(f"{result['run']}: not logged to W&B, its results are saved locally")

def note_problem(message):
    # everything that went wrong overnight, in one file to read in the morning
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "problems.log", "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M} {message}\n")
    print(message)

def run_with_retries(args):
    # returns the result, or None if every attempt failed
    name = round_name(*args[:3], args[4], args[5])
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return run_in_process(run_round, *args, timeout=ROUND_TIMEOUT)
        except RuntimeError as error:
            note_problem(f"{name}: attempt {attempt} of {ATTEMPTS} failed: {error}")
            if attempt < ATTEMPTS:
                time.sleep(RETRY_WAIT)
    return None

def rounds_to_run(algorithm, windows, seeds, hyperparams, use_month):
    todo = []
    for seed in seeds:
        for window in windows:
            for scored in SCORED_MONTHS:
                path = result_path(algorithm, scored, window, seed, use_month)

                # a round is finished only when both its result and predictions exist with the same settings
                if path.exists():
                    if json.loads(path.read_text())["hyperparams"] != hyperparams[window]:
                        raise SystemExit(f"{path} used different settings: move the old results away before running again")
                    if predictions_path(algorithm, scored, window, seed, use_month).exists():
                        continue
                todo.append((scored, window, seed))
    return todo

def run_all(algorithm, windows, seeds, hyperparams, use_month=True):
    # returns the names of the rounds that failed every attempt
    todo = rounds_to_run(algorithm, windows, seeds, hyperparams, use_month)
    print(f"{algorithm}: {len(todo)} rounds to run, {len(windows) * len(seeds) * len(SCORED_MONTHS) - len(todo)} already finished")

    failed = []
    for number, (scored, window, seed) in enumerate(todo, start=1):
        name = round_name(algorithm, scored, window, seed, use_month)
        print(f"\n[{number}/{len(todo)}] {name}")

        result = run_with_retries((algorithm, scored, window, hyperparams[window], seed, use_month,
                                   predictions_path(algorithm, scored, window, seed, use_month)))
        if result is None:
            failed.append(name)
            continue

        save_result(result, result_path(algorithm, scored, window, seed, use_month))
        log_round_safely(result)
    return failed

def summarize(algorithm, seeds, use_month=True):
    # mean, month std, and seed std of every score, for each window whose rounds are all finished
    summary = {}
    for window in WINDOWS:
        paths = {(seed, scored): result_path(algorithm, scored, window, seed, use_month) for seed in seeds for scored in SCORED_MONTHS}
        missing = sum(not path.exists() for path in paths.values())
        if missing:
            print(f"window {window}: {missing} of {len(paths)} rounds missing, left out")
            continue

        results = {key: json.loads(path.read_text()) for key, path in paths.items()}
        first = next(iter(results.values()))["hyperparams"]
        if any(result["hyperparams"] != first for result in results.values()):
            raise SystemExit(f"window {window} rounds used different settings: move the old results away before summarizing")

        scores = {key: {**result["scored"], "train_seconds": result["train_seconds"], "iterations": result["iterations"]}
                  for key, result in results.items()}

        # month to month: average the seeds inside each month first; seed to seed: average the months inside each seed first
        by_month = [mean_and_std([scores[seed, scored] for seed in seeds])["mean"] for scored in SCORED_MONTHS]
        by_seed = [mean_and_std([scores[seed, scored] for scored in SCORED_MONTHS])["mean"] for seed in seeds]
        months = mean_and_std(by_month)

        if len(seeds) > 1:
            seed_std = mean_and_std(by_seed)["std"]
        else:
            # logistic regression gives the same result for every seed; one seed of a tree model says nothing about seeds
            seed_std = {score: 0.0 if algorithm == "logistic_regression" else None for score in months["mean"]}

        summary[window] = {"mean": months["mean"], "month_std": months["std"], "seed_std": seed_std}
        lift = "pr_auc_over_floor"
        print(f"window {window}: lift {months['mean'][lift]:.3f} ± {months['std'][lift]:.3f} over months, "
              f"seed std {'not measured' if seed_std[lift] is None else format(seed_std[lift], '.4f')}")

    all_seeds = SEEDS[:1] if algorithm == "logistic_regression" else SEEDS
    seed_part = "" if list(seeds) == all_seeds else "".join(f"-seed{seed}" for seed in seeds)
    name = f"{algorithm}{'' if use_month else '-no-month'}{seed_part}-summary.json"
    save_result({"algorithm": algorithm, "use_month": use_month, "seeds": seeds, "scored_months": SCORED_MONTHS,
                 "windows": summary}, RESULTS / name)
    return summary

def main():
    parser = argparse.ArgumentParser(description="EVAL-9: rolling evaluation, one model per window, month, and seed")
    parser.add_argument("--algorithm", choices=sorted(FIT), required=True)
    parser.add_argument("--window", type=int, nargs="+", choices=WINDOWS, default=WINDOWS, help="training window lengths in months (default: all)")
    parser.add_argument("--seed", type=int, nargs="+", choices=SEEDS, help="default: all three, or only the first for logistic regression")
    parser.add_argument("--no-month", action="store_true", help="EXP-3: leave out Month (XGBoost only)")
    parser.add_argument("--summary", action="store_true", help="only average the finished rounds, train nothing")
    args = parser.parse_args()

    if args.no_month and args.algorithm != "xgboost":
        parser.error("--no-month is only for xgboost")

    # logistic regression is deterministic, so more seeds would only repeat the same result (EVAL-6)
    default_seeds = SEEDS[:1] if args.algorithm == "logistic_regression" else SEEDS
    seeds = [seed for seed in SEEDS if seed in args.seed] if args.seed else default_seeds
    windows = [window for window in WINDOWS if window in args.window]
    use_month = not args.no_month

    failed = []
    if not args.summary:
        hyperparams = load_settings(args.algorithm)
        missing = [window for window in windows if window not in hyperparams]
        if missing:
            parser.error(f"no tuned settings for windows {missing}")
        failed = run_all(args.algorithm, windows, seeds, hyperparams, use_month)

    print()
    summarize(args.algorithm, seeds, use_month)

    if failed:
        print(f"\n{len(failed)} rounds failed, see {RESULTS / 'problems.log'}. Run the same command again to retry them:")
        for name in failed:
            print(f"  {name}")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
