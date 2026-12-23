# Tests for the Brier score (EVAL-7) and the seed averages (EVAL-6) in src/evaluation.py. They use small made-up arrays, so they do not need the data folder.
# Run from the project root: uv run pytest
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# the tests import src the way "python -m src..." does from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import (SEEDS, brier_scores, compute_loss, evaluate, mean_and_std, score_at_threshold,
                            validation_summary)

# 2 late flights out of 5, late rate 0.4
LATE = pd.Series([1, 0, 0, 1, 0])
PROBABILITIES = np.array([0.8, 0.3, 0.1, 0.4, 0.2])


def test_brier_matches_hand_calculation():
    scores = brier_scores(LATE, PROBABILITIES)
    # (0.2^2 + 0.3^2 + 0.1^2 + 0.6^2 + 0.2^2) / 5
    assert scores["brier"] == pytest.approx(0.54 / 5)
    # always predicting the late rate scores 0.4 * 0.6 = 0.24
    assert scores["brier_skill"] == pytest.approx(1 - 0.108 / 0.24)


def test_always_predicting_the_late_rate_has_no_skill():
    assert brier_scores(LATE, np.full(5, 0.4))["brier_skill"] == pytest.approx(0)


def test_perfect_predictions_score_1():
    scores = brier_scores(LATE, LATE.to_numpy(dtype=float))
    assert scores == {"brier": 0.0, "brier_skill": 1.0}


def test_wrong_overall_level_is_worse_than_no_skill():
    assert brier_scores(LATE, np.full(5, 0.9))["brier_skill"] < 0


def test_halving_probabilities_changes_brier_but_not_pr_auc():
    # same order of flights, wrong level: the reason Brier is reported next to PR-AUC
    halved = PROBABILITIES / 2
    before, after = compute_loss(LATE, PROBABILITIES), compute_loss(LATE, halved)
    assert after["pr_auc"] == before["pr_auc"]
    assert after["brier"] > before["brier"]


def test_every_score_dictionary_has_the_same_brier_scores():
    expected = brier_scores(LATE, PROBABILITIES)
    metrics = evaluate(LATE, PROBABILITIES)
    for scores in (metrics, validation_summary(metrics, LATE.mean()), compute_loss(LATE, PROBABILITIES),
                   score_at_threshold(LATE, PROBABILITIES, 0.35)):
        assert {key: scores[key] for key in expected} == expected


def test_seeds_are_three_different_values():
    assert len(set(SEEDS)) == 3


def test_mean_and_std_match_hand_calculation():
    result = mean_and_std([{"pr_auc": 0.30}, {"pr_auc": 0.32}, {"pr_auc": 0.34}])
    assert result["mean"]["pr_auc"] == pytest.approx(0.32)
    # sample std: sqrt((0.02^2 + 0 + 0.02^2) / 2)
    assert result["std"]["pr_auc"] == pytest.approx(0.02)


def test_mean_and_std_leave_out_the_confusion_matrix():
    runs = [score_at_threshold(LATE, PROBABILITIES, threshold) for threshold in (0.15, 0.35, 0.5)]
    result = mean_and_std(runs)
    assert set(result["mean"]) == set(result["std"]) == set(runs[0]) - {"confusion_matrix"}


def test_month_std_and_seed_std_are_different_averages():
    # 2 seeds x 2 months: months differ by 0.4, seeds by 0.02
    lift = {("s1", "Jan"): 1.40, ("s1", "Feb"): 1.80, ("s2", "Jan"): 1.42, ("s2", "Feb"): 1.82}

    # month to month: average the seeds inside each month first
    months = [{"lift": (lift["s1", month] + lift["s2", month]) / 2} for month in ("Jan", "Feb")]
    # seed to seed: average the months inside each seed first
    seeds = [{"lift": (lift[seed, "Jan"] + lift[seed, "Feb"]) / 2} for seed in ("s1", "s2")]

    by_month, by_seed = mean_and_std(months), mean_and_std(seeds)
    assert by_month["mean"]["lift"] == pytest.approx(by_seed["mean"]["lift"])
    assert by_month["std"]["lift"] == pytest.approx(0.4 / 2**0.5)
    assert by_seed["std"]["lift"] == pytest.approx(0.02 / 2**0.5)
