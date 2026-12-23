# Tests for the Brier score in src/evaluation.py (EVAL-7). They use small made-up arrays, so they do not need the data folder.
# Run from the project root: uv run pytest
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# the tests import src the way "python -m src..." does from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import brier_scores, compute_loss, evaluate, score_at_threshold, validation_summary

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
