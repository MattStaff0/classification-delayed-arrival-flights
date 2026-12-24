"""Tests for MOD-6 and EXP-6: tuning on Aug 2025 only, and the settings file the pipeline reads."""

import json

import pytest

from src import rolling_evaluation, tuning
from src.baseline import logistic_regression
from src.rolling_evaluation import WINDOWS, load_settings, run_round
from src.tuning import load_tuning_data, tune_all_windows, tune_logistic_regression
from test_rolling_evaluation import small_round   # five small made-up months, May to Sep 2025


@pytest.mark.parametrize("window, first", [(3, "2025-05"), (6, "2025-02"), (9, "2024-11"), (12, "2024-08"),
                                           (18, "2024-02"), (24, "2023-08"), (36, "2022-08")])
def test_only_months_before_the_first_scored_month_are_loaded(monkeypatch, window, first):
    loaded = []

    def fake_load(months):
        loaded.extend(months)
        return {tuning.TARGET: None}

    monkeypatch.setattr(tuning, "load_months", fake_load)
    load_tuning_data(window)
    assert len(loaded) == window + 1
    assert loaded[0] == first and loaded[-2:] == ["2025-07", "2025-08"]


def test_every_c_is_tried_and_the_best_pr_auc_wins(small_round):
    (small_round / "2025-09.parquet").unlink()   # tuning must work without the scored month
    tries, best = tune_logistic_regression(3)

    assert [one["hyperparams"]["C"] for one in tries] == tuning.C_VALUES
    assert best["validation"]["pr_auc"] == max(one["validation"]["pr_auc"] for one in tries)
    # what EXP-6 has to report for each try
    for one in tries:
        assert {"pr_auc", "pr_auc_over_floor", "f1"} <= set(one["validation"])
        assert "pr_auc_over_floor" in one["train"]
        assert one["iterations"] > 0
        assert one["converged"] is True


def test_fit_that_does_not_converge_is_marked(small_round, monkeypatch):
    monkeypatch.setattr(logistic_regression, "MAX_ITERS", 1)
    monkeypatch.setattr(tuning, "C_VALUES", [1.0])
    tries, _ = tune_logistic_regression(3)
    assert tries[0]["converged"] is False


def test_other_algorithms_are_refused(fake_tuning, tmp_path):
    # their settings files must never hold logistic regression's C
    with pytest.raises(ValueError, match="not written yet"):
        tune_all_windows("xgboost")
    assert not (tmp_path / "xgboost.json").exists()


def test_c_reaches_the_model(small_round):
    # a very strong penalty pushes every probability toward the training late rate
    strong, weak = (tuning.try_settings("logistic_regression", load_tuning_data(3), {"C": c}) for c in (1e-7, 1.0))
    assert strong["train"]["log_loss"] > weak["train"]["log_loss"] + 0.01


@pytest.fixture
def fake_tuning(tmp_path, monkeypatch):
    # tuning is replaced by made-up tries whose best C is different for every window
    logged = []

    def fake_tune(window):
        tries = [{"hyperparams": {"C": c}, "validation": {"pr_auc": score}} for c, score in ((window / 10, 0.4), (1.0, 0.3))]
        return tries, tries[0]

    for module in (tuning, rolling_evaluation):
        monkeypatch.setattr(module, "SETTINGS", tmp_path)
    monkeypatch.setattr(tuning, "tune_logistic_regression", fake_tune)
    monkeypatch.setattr(tuning, "run_in_process", lambda function, *args: function(*args))
    monkeypatch.setattr(tuning, "log_round_safely", lambda result, tags: logged.append((result, tags)))
    return logged


def test_pipeline_can_read_the_winners(fake_tuning):
    tune_all_windows("logistic_regression")
    assert load_settings("logistic_regression") == {window: {"C": window / 10} for window in WINDOWS}


def test_crash_keeps_finished_windows_but_writes_no_winners(fake_tuning, tmp_path, monkeypatch):
    working = tuning.tune_logistic_regression

    def crash_at_12(window):
        if window == 12:
            raise RuntimeError("out of memory")
        return working(window)

    monkeypatch.setattr(tuning, "tune_logistic_regression", crash_at_12)
    with pytest.raises(RuntimeError):
        tune_all_windows("logistic_regression")
    assert list(json.loads((tmp_path / "logistic_regression-all-tries.json").read_text())) == ["3", "6", "9"]
    assert not (tmp_path / "logistic_regression.json").exists()


def test_every_try_is_logged_with_its_tags(fake_tuning):
    tune_all_windows("logistic_regression")
    names = [result["run"] for result, _ in fake_tuning]
    assert len(set(names)) == len(names) == 2 * len(WINDOWS)

    result, tags = fake_tuning[0]
    assert result["run"] == "EXP-6-logistic_regression-window3-C0.3"
    assert result["train_months"] == ["2025-05", "2025-07"] and result["validation_month"] == "2025-08"
    assert tags == ["paper", "tuning", "RQ1", "EXP-6", "logistic-regression", "window-3", "with-month"]


def test_tuned_settings_run_in_a_round(small_round):
    _, best = tune_logistic_regression(3)
    result = run_round("logistic_regression", "2025-09", 3, best["hyperparams"], seed=42)
    assert result["validation"]["pr_auc"] == pytest.approx(best["validation"]["pr_auc"])
