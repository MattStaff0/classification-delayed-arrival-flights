# Tests for src/rolling_evaluation.py (EVAL-9).
# Run from the project root: uv run pytest
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import rolling_evaluation
from src.evaluation import SEEDS, score_at_threshold
from src.rolling_evaluation import (SCORED_MONTHS, TEXT_COLUMNS, WINDOWS, load_months, load_settings, predictions_path,
                                    result_path, round_months, round_tags, run_all, run_in_process, run_round,
                                    save_result, summarize)

ROUNDS = [(scored, window) for scored in SCORED_MONTHS for window in WINDOWS]


def test_scored_months_are_sep_2025_to_aug_2026():
    assert len(SCORED_MONTHS) == 12
    assert (SCORED_MONTHS[0], SCORED_MONTHS[-1]) == ("2025-09", "2026-08")


def test_six_month_window_worked_out_by_hand():
    train, validation, scored = round_months("2026-03", 6)
    assert train == ["2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01"]
    assert (validation, scored) == ("2026-02", "2026-03")


# first training month of each window, from the table in docs/architecture/architecture-design.md
@pytest.mark.parametrize("window, first_round, last_round", [
    (3, "2025-05", "2026-04"), (6, "2025-02", "2026-01"), (9, "2024-11", "2025-10"), (12, "2024-08", "2025-07"),
    (18, "2024-02", "2025-01"), (24, "2023-08", "2024-07"), (36, "2022-08", "2023-07")])
def test_windows_start_where_the_design_says(window, first_round, last_round):
    assert round_months("2025-09", window)[0][0] == first_round
    assert round_months("2026-08", window)[0][0] == last_round


@pytest.mark.parametrize("scored, window", ROUNDS)
def test_months_are_consecutive_and_never_overlap(scored, window):
    train, validation, returned = round_months(scored, window)
    assert len(train) == window
    assert returned == scored

    # training, then validation, then scoring, with no gap and no repeat
    months = train + [validation, scored]
    expected = [str(month) for month in pd.period_range(end=scored, periods=window + 2, freq="M")]
    assert months == expected


@pytest.mark.parametrize("scored", SCORED_MONTHS)
def test_every_window_ends_in_the_same_month(scored):
    rounds = [round_months(scored, window) for window in WINDOWS]
    assert len({(train[-1], validation) for train, validation, _ in rounds}) == 1


@pytest.mark.parametrize("scored", ["2026-09", "2026-10", "2025-08"])
def test_other_months_are_refused(scored):
    # Sep and Oct 2026 are the final test
    with pytest.raises(ValueError, match="not a scored month"):
        round_months(scored, 12)


def test_other_windows_are_refused():
    with pytest.raises(ValueError, match="not one of the paper"):
        round_months("2026-03", 7)


@pytest.fixture
def two_months(tmp_path, monkeypatch):
    # two small monthly files whose airport lists only partly match, like the real ones
    origins = {"2025-01": ["DFW", "ORD", "DFW"], "2025-02": ["ATL", "DFW"]}
    for month, values in origins.items():
        df = pd.DataFrame({col: values for col in TEXT_COLUMNS})
        df["FlightDate"] = pd.Timestamp(f"{month}-01")
        df.astype({col: "category" for col in TEXT_COLUMNS}).to_parquet(tmp_path / f"{month}.parquet", index=False)
    monkeypatch.setattr(rolling_evaluation, "PROCESSED", tmp_path)


def test_load_months_keeps_every_flight_in_month_order(two_months):
    df = load_months(["2025-01", "2025-02"])
    assert df["Origin"].tolist() == ["DFW", "ORD", "DFW", "ATL", "DFW"]
    assert df["FlightDate"].dt.month.tolist() == [1, 1, 1, 2, 2]
    assert df.index.tolist() == [0, 1, 2, 3, 4]
    assert df.notna().all().all()


def test_load_months_keeps_categories_with_one_shared_list(two_months):
    df = load_months(["2025-01", "2025-02"])
    for col in TEXT_COLUMNS:
        assert df[col].dtype == "category"
        assert df[col].cat.categories.tolist() == ["ATL", "DFW", "ORD"]


def test_load_months_lists_only_the_months_it_was_given(two_months):
    # training must not know about ATL, which first appears in the next month
    assert load_months(["2025-01"])["Origin"].cat.categories.tolist() == ["DFW", "ORD"]


SETTINGS = {
    "xgboost": {"max_depth": 3, "subsample": 0.5},
    "lightgbm": {"num_leaves": 7, "subsample": 0.5},
    "logistic_regression": {"C": 1.0},
}


def small_month(month, seed, airports=("DFW", "ORD", "ATL")):
    # 400 made-up flights; flights in the evening block are late more often, so there is something to learn
    rng = np.random.default_rng(seed)
    evening = rng.random(400) < 0.5
    origin = rng.choice(airports, 400)
    block = np.where(evening, "1800-1859", "0800-0859")
    df = pd.DataFrame({
        "FlightDate": pd.Timestamp(f"{month}-01"), "Month": int(month[5:]), "DayofMonth": rng.integers(1, 29, 400),
        "DayOfWeek": rng.integers(1, 8, 400), "Reporting_Airline": rng.choice(["AA", "DL"], 400), "Origin": origin,
        "Dest": "DEN", "CRSElapsedTime": rng.integers(60, 300, 400), "Distance": rng.integers(200, 2000, 400),
        "DepTimeBlk": block, "ArrTimeBlk": block, "OriginState": origin, "DestState": "CO",
        "OriginCityMarketID": pd.Series(origin).map({"DFW": 1, "ORD": 2, "ATL": 3, "NEW": 4}), "DestCityMarketID": 5,
        "ArrDel15": (rng.random(400) < np.where(evening, 0.6, 0.1)).astype("int8")})
    return df.astype({col: "category" for col in TEXT_COLUMNS})


@pytest.fixture
def small_round(tmp_path, monkeypatch):
    # the five months of the 3-month round that scores Sep 2025; airport NEW first appears in the scored month
    for seed, month in enumerate(["2025-05", "2025-06", "2025-07", "2025-08"]):
        small_month(month, seed).to_parquet(tmp_path / f"{month}.parquet", index=False)
    small_month("2025-09", 9, airports=("DFW", "ORD", "NEW")).to_parquet(tmp_path / "2025-09.parquet", index=False)
    monkeypatch.setattr(rolling_evaluation, "PROCESSED", tmp_path)
    return tmp_path


@pytest.mark.parametrize("algorithm", SETTINGS)
def test_round_uses_the_right_months_and_rows(small_round, algorithm):
    result = run_round(algorithm, "2025-09", 3, SETTINGS[algorithm], seed=42)
    assert result["train_months"] == ["2025-05", "2025-07"]
    assert (result["validation_month"], result["scored_month"]) == ("2025-08", "2025-09")
    assert result["train_rows"] == 1200
    assert sum(result["scored"]["confusion_matrix"].values()) == 400
    # evening flights are late more often, so a working model beats no-skill
    assert result["scored"]["pr_auc_over_floor"] > 1.2


@pytest.mark.parametrize("algorithm", SETTINGS)
def test_scored_month_uses_the_validation_threshold(small_round, algorithm):
    result = run_round(algorithm, "2025-09", 3, SETTINGS[algorithm], seed=42)
    assert result["scored"]["threshold"] == result["validation"]["threshold"]


@pytest.mark.parametrize("algorithm", SETTINGS)
def test_scored_month_cannot_change_the_model(small_round, algorithm):
    # flip every label in the scored month: only the scored results may change
    before = run_round(algorithm, "2025-09", 3, SETTINGS[algorithm], seed=42)
    path = small_round / "2025-09.parquet"
    df = pd.read_parquet(path)
    df["ArrDel15"] = 1 - df["ArrDel15"]
    df.to_parquet(path, index=False)
    after = run_round(algorithm, "2025-09", 3, SETTINGS[algorithm], seed=42)

    for part in ("iterations", "train", "validation"):
        assert after[part] == before[part]
    assert after["scored"]["pr_auc"] != before["scored"]["pr_auc"]


@pytest.mark.parametrize("algorithm", SETTINGS)
def test_same_seed_gives_the_same_scores(small_round, algorithm):
    first, second = (run_round(algorithm, "2025-09", 3, SETTINGS[algorithm], seed=2026) for _ in range(2))
    assert first["scored"] == second["scored"]


def test_every_round_has_its_own_file():
    rounds = [(algorithm, scored, window, seed) for algorithm in SETTINGS for scored in SCORED_MONTHS
              for window in WINDOWS for seed in (42, 2026, 115)]
    rounds += [(*one, False) for one in rounds if one[0] == "xgboost"]   # EXP-3, without Month
    paths = {result_path(*one) for one in rounds}
    assert len(paths) == len(rounds)
    assert result_path("xgboost", "2025-09", 12, 42).name == "xgboost-window12-2025-09-seed42.json"


def test_saved_result_can_be_read_back(tmp_path):
    path = tmp_path / "xgboost" / "one.json"
    save_result({"window": 12}, path)
    assert json.loads(path.read_text()) == {"window": 12}
    assert [file.name for file in path.parent.iterdir()] == ["one.json"]


def test_crash_while_saving_leaves_no_json(tmp_path):
    path = tmp_path / "one.json"
    with pytest.raises(TypeError):
        save_result({"window": 12, "bad": object()}, path)   # json cannot write object()
    assert not path.exists()


@pytest.fixture
def fake_rounds(tmp_path, monkeypatch):
    # run_round is replaced by one that only records what it was asked to do, in this process and without W&B
    calls = []

    def fake_run_round(algorithm, scored, window, hyperparams, seed, use_month, path):
        calls.append((scored, window, hyperparams, seed))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return {"scored_month": scored, "window": window, "hyperparams": hyperparams}

    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(rolling_evaluation, "PREDICTIONS", tmp_path / "predictions")
    monkeypatch.setattr(rolling_evaluation, "RETRY_WAIT", 0)
    monkeypatch.setattr(rolling_evaluation, "run_round", fake_run_round)
    monkeypatch.setattr(rolling_evaluation, "run_in_process", lambda function, *args, timeout=None: function(*args))
    monkeypatch.setattr(rolling_evaluation, "log_round_safely", lambda result: None)
    return calls


def finished_path(scored):
    return result_path("xgboost", scored, 3, 42)


def test_run_all_gives_each_window_its_own_settings(fake_rounds):
    settings = {3: {"max_depth": 3}, 12: {"max_depth": 9}}
    assert run_all("xgboost", [3, 12], [42, 2026], settings) == []
    assert len(fake_rounds) == 2 * 2 * 12
    for _, window, hyperparams, _ in fake_rounds:
        assert hyperparams == settings[window]


def test_run_all_skips_only_finished_rounds(fake_rounds):
    # one round is finished, another was cut off while saving
    finished = {"done": True, "hyperparams": {}}
    save_result(finished, finished_path("2025-09"))
    predictions = predictions_path("xgboost", "2025-09", 3, 42)
    predictions.parent.mkdir(parents=True)
    predictions.touch()
    Path(f"{finished_path('2025-10')}.part").write_text('{"cut off')

    run_all("xgboost", [3], [42], {3: {}})
    assert [scored for scored, *_ in fake_rounds] == SCORED_MONTHS[1:]
    assert json.loads(finished_path("2025-09").read_text()) == finished

    # everything is finished now, so a second run does nothing
    fake_rounds.clear()
    run_all("xgboost", [3], [42], {3: {}})
    assert fake_rounds == []


def test_round_without_its_predictions_runs_again(fake_rounds):
    # data/ is not in git, so another computer can have the results without the predictions
    run_all("xgboost", [3], [42], {3: {}})
    predictions_path("xgboost", "2026-01", 3, 42).unlink()
    fake_rounds.clear()
    run_all("xgboost", [3], [42], {3: {}})
    assert [scored for scored, *_ in fake_rounds] == ["2026-01"]


def test_run_all_refuses_to_mix_settings(fake_rounds):
    run_all("xgboost", [3], [42], {3: {"max_depth": 3}})
    with pytest.raises(SystemExit, match="different settings"):
        run_all("xgboost", [3], [42], {3: {"max_depth": 4}})


def failing_run_in_process(failures):
    # fails for the month in failures until its count runs out
    def run(function, *args, timeout=None):
        scored = args[1]
        if failures.get(scored, 0) > 0:
            failures[scored] -= 1
            raise RuntimeError("out of memory")
        return function(*args)
    return run


def test_failed_round_is_retried(fake_rounds, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "run_in_process", failing_run_in_process({"2025-11": 2}))
    assert run_all("xgboost", [3], [42], {3: {}}) == []
    assert finished_path("2025-11").exists()
    assert (rolling_evaluation.RESULTS / "problems.log").read_text().count("xgboost-window3-2025-11-seed42") == 2


def test_round_that_keeps_failing_does_not_stop_the_rest(fake_rounds, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "run_in_process", failing_run_in_process({"2025-11": 3}))
    assert run_all("xgboost", [3], [42], {3: {}}) == ["xgboost-window3-2025-11-seed42"]
    assert not finished_path("2025-11").exists()
    assert len(fake_rounds) == 11

    # the same command again runs only the round that failed
    fake_rounds.clear()
    assert run_all("xgboost", [3], [42], {3: {}}) == []
    assert [scored for scored, *_ in fake_rounds] == ["2025-11"]


def test_run_in_process_uses_a_new_process():
    assert run_in_process(os.getpid) != os.getpid()


def test_run_in_process_reports_errors_crashes_and_hangs():
    with pytest.raises(RuntimeError, match="ValueError"):
        run_in_process(int, "not a number")
    # os._exit ends the process at once, like macOS does when memory runs out
    with pytest.raises(RuntimeError, match="process died, exit code 7"):
        run_in_process(os._exit, 7)
    start = time.perf_counter()
    with pytest.raises(RuntimeError, match="still running"):
        run_in_process(time.sleep, 60, timeout=1)
    assert time.perf_counter() - start < 20


def test_wandb_problem_never_fails_a_round(tmp_path, monkeypatch):
    def no_internet(function, *args, timeout=None):
        raise RuntimeError("no internet")
    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path)
    monkeypatch.setattr(rolling_evaluation, "run_in_process", no_internet)
    rolling_evaluation.log_round_safely({"run": "one-round"})
    assert "one-round: not logged to W&B" in (tmp_path / "problems.log").read_text()


def test_result_records_its_settings_and_predictions(small_round, tmp_path):
    path = tmp_path / "predictions" / "one.parquet"
    result = run_round("xgboost", "2025-09", 3, SETTINGS["xgboost"], seed=42, predictions_path=path)
    assert result["hyperparams"] == SETTINGS["xgboost"]

    # the saved flights give the same scores as the result, so the bootstrap can start from them
    saved = pd.read_parquet(path)
    scores = score_at_threshold(saved["ArrDel15"], saved["probability"].to_numpy(), result["scored"]["threshold"])
    assert scores == result["scored"]
    assert saved["FlightDate"].dt.strftime("%Y-%m").unique().tolist() == ["2025-09"]


def test_only_xgboost_can_leave_out_month(small_round):
    result = run_round("xgboost", "2025-09", 3, SETTINGS["xgboost"], seed=42, use_month=False)
    assert result["run"] == "xgboost-window3-2025-09-seed42-no-month"
    with pytest.raises(ValueError, match="only XGBoost"):
        run_round("lightgbm", "2025-09", 3, SETTINGS["lightgbm"], seed=42, use_month=False)


def test_month_is_a_feature_unless_left_out(small_round, monkeypatch):
    seen = []
    real_fit = rolling_evaluation.FIT["xgboost"]

    def recording_fit(training, *args):
        seen.append(list(training.columns))
        return real_fit(training, *args)

    monkeypatch.setitem(rolling_evaluation.FIT, "xgboost", recording_fit)
    for use_month in (True, False):
        run_round("xgboost", "2025-09", 3, SETTINGS["xgboost"], seed=42, use_month=use_month)
    assert len(seen[0]) == 14 and "Month" in seen[0]
    assert len(seen[1]) == 13 and "Month" not in seen[1]


def test_tags_name_the_questions_a_round_answers():
    def tags(algorithm, window, use_month=True):
        result = {"algorithm": algorithm, "window": window, "scored_month": "2025-09", "seed": 42, "use_month": use_month}
        return round_tags(result)

    assert tags("xgboost", 12) == ["paper", "rolling", "RQ1", "RQ2", "RQ4", "xgboost", "window-12", "score-2025-09",
                                   "seed-42", "with-month"]
    assert "RQ1" not in tags("xgboost", 3)
    # 36 months of XGBoost is also the 100% baseline of the data amount experiment (EXP-13)
    assert tags("xgboost", 36)[2:5] == ["RQ2", "RQ3", "RQ4"]
    assert "RQ3" not in tags("xgboost", 36, use_month=False) + tags("lightgbm", 36)
    assert "RQ2" not in tags("logistic_regression", 12)
    assert {"RQ2", "no-month"} <= set(tags("xgboost", 12, use_month=False))


def test_settings_are_found_by_window_number(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "SETTINGS", tmp_path)
    with pytest.raises(SystemExit, match="tune xgboost first"):
        load_settings("xgboost")
    (tmp_path / "xgboost.json").write_text(json.dumps({12: {"max_depth": 9}}))
    assert load_settings("xgboost") == {12: {"max_depth": 9}}


def save_made_up_round(algorithm, scored, window, seed, lift, hyperparams=None):
    save_result({"hyperparams": hyperparams or {}, "scored": {"pr_auc_over_floor": lift}, "train_seconds": 1.0, "iterations": 5},
                result_path(algorithm, scored, window, seed))


def test_summary_has_both_stds(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path)
    # month m has lift 1 + m / 10, and seed 2 is always 0.02 higher than seed 1
    for number, scored in enumerate(SCORED_MONTHS):
        for seed, extra in ((1, 0), (2, 0.02)):
            save_made_up_round("xgboost", scored, 3, seed, 1 + number / 10 + extra)
    window = summarize("xgboost", [1, 2])[3]

    assert window["mean"]["pr_auc_over_floor"] == pytest.approx(1 + 0.55 + 0.01)
    assert window["month_std"]["pr_auc_over_floor"] == pytest.approx(np.std(np.arange(12) / 10, ddof=1))
    assert window["seed_std"]["pr_auc_over_floor"] == pytest.approx(0.02 / 2**0.5)


def test_summary_refuses_to_mix_settings(tmp_path, monkeypatch):
    # seed 2 was run after tuning again
    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path)
    for scored in SCORED_MONTHS:
        save_made_up_round("xgboost", scored, 3, 1, 1.5, {"max_depth": 3})
        save_made_up_round("xgboost", scored, 3, 2, 1.5, {"max_depth": 4})
    with pytest.raises(SystemExit, match="different settings"):
        summarize("xgboost", [1, 2])


def test_summary_leaves_out_unfinished_windows_and_never_writes_nan(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path)
    for algorithm in ("logistic_regression", "xgboost"):
        for scored in SCORED_MONTHS:
            save_made_up_round(algorithm, scored, 3, 42, 1.5)
        save_made_up_round(algorithm, "2025-09", 6, 42, 1.5)   # 1 of 12 rounds

    logistic, xgboost = summarize("logistic_regression", [42]), summarize("xgboost", [42])
    assert list(logistic) == list(xgboost) == [3]
    # deterministic, so 0; one seed of a tree model cannot say how much seeds matter
    assert logistic[3]["seed_std"]["pr_auc_over_floor"] == 0
    assert xgboost[3]["seed_std"]["pr_auc_over_floor"] is None
    assert "NaN" not in (tmp_path / "xgboost-seed42-summary.json").read_text()


def test_partial_run_keeps_the_full_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(rolling_evaluation, "RESULTS", tmp_path)
    for scored in SCORED_MONTHS:
        for seed in SEEDS:
            save_made_up_round("xgboost", scored, 3, seed, 1.5)
    summarize("xgboost", SEEDS)
    full = (tmp_path / "xgboost-summary.json").read_text()
    summarize("xgboost", [42])
    assert (tmp_path / "xgboost-summary.json").read_text() == full
    assert json.loads((tmp_path / "xgboost-seed42-summary.json").read_text())["seeds"] == [42]

    # a round is gone, so the old average must not stay in the file
    result_path("xgboost", "2025-09", 3, 115).unlink()
    summarize("xgboost", SEEDS)
    assert json.loads((tmp_path / "xgboost-summary.json").read_text())["windows"] == {}


@pytest.mark.parametrize("typed, seeds, windows", [
    (["--algorithm", "xgboost"], SEEDS, WINDOWS),
    (["--algorithm", "logistic_regression"], SEEDS[:1], WINDOWS),
    (["--algorithm", "xgboost", "--seed", "2026", "42", "42", "--window", "12", "3", "3"], [42, 2026], [3, 12]),
])
def test_command_uses_each_seed_and_window_once(monkeypatch, typed, seeds, windows):
    asked = {}
    monkeypatch.setattr(sys, "argv", ["rolling_evaluation", *typed])
    monkeypatch.setattr(rolling_evaluation, "load_settings", lambda algorithm: {window: {} for window in WINDOWS})
    monkeypatch.setattr(rolling_evaluation, "run_all", lambda algorithm, windows, seeds, *rest: asked.update(run=(windows, seeds)) or [])
    monkeypatch.setattr(rolling_evaluation, "summarize", lambda algorithm, seeds, use_month: asked.update(summary=seeds))
    assert rolling_evaluation.main() == 0
    assert asked == {"run": (windows, seeds), "summary": seeds}


def test_prediction_files_do_not_share_names():
    assert predictions_path("xgboost", "2025-09", 3, 42) != predictions_path("xgboost", "2025-09", 3, 42, False)
