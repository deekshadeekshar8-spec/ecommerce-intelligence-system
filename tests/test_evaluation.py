"""Tests for evaluation.py (Part C)."""

import pandas as pd
import pytest

from config import EVALUATION_LABEL_ORDER
from evaluation import (
    ERROR_EXPLANATIONS,
    evaluate_baseline,
    evaluate_predictions,
    incorrect_predictions,
    load_reviews,
    prediction_details,
)


@pytest.fixture
def reviews():
    return load_reviews()


def test_supplied_predictions_are_preserved(reviews):
    assert list(reviews["reference_label"]) == ["Mixed", "Positive", "Negative", "Neutral"]
    assert list(reviews["supplied_llm_prediction"]) == ["Positive", "Positive", "Negative", "Positive"]


def test_baseline_accuracy_is_50_percent(reviews):
    result = evaluate_baseline(reviews)
    assert result.accuracy == pytest.approx(0.50)
    assert result.correct_count == 2
    assert result.incorrect_count == 2
    assert result.total == 4


def test_confusion_matrix_uses_fixed_label_order(reviews):
    matrix = evaluate_baseline(reviews).confusion_matrix
    assert list(matrix.index) == EVALUATION_LABEL_ORDER == ["Mixed", "Negative", "Neutral", "Positive"]
    assert list(matrix.columns) == EVALUATION_LABEL_ORDER
    # Rows = reference, columns = predicted.
    assert matrix.loc["Mixed", "Positive"] == 1
    assert matrix.loc["Neutral", "Positive"] == 1
    assert matrix.loc["Negative", "Negative"] == 1
    assert matrix.loc["Positive", "Positive"] == 1
    assert int(matrix.to_numpy().sum()) == 4
    # Diagonal = correct predictions.
    assert sum(matrix.loc[label, label] for label in EVALUATION_LABEL_ORDER) == 2


def test_incorrect_predictions_are_identified(reviews):
    wrong = incorrect_predictions(reviews)
    assert list(wrong["review_id"]) == ["R1", "R4"]
    assert list(wrong["reference_label"]) == ["Mixed", "Neutral"]
    assert list(wrong["prediction"]) == ["Positive", "Positive"]
    assert list(wrong["why_incorrect"]) == [ERROR_EXPLANATIONS["R1"], ERROR_EXPLANATIONS["R4"]]


def test_prediction_details_flags(reviews):
    details = prediction_details(reviews)
    assert list(details["is_correct"]) == [False, True, True, False]


def test_classification_report_contains_all_labels(reviews):
    report = evaluate_baseline(reviews).classification_report
    for label in EVALUATION_LABEL_ORDER:
        assert label in report.index
    assert report.loc["Positive", "recall"] == pytest.approx(1.0)
    assert report.loc["Positive", "precision"] == pytest.approx(1 / 3)
    assert "accuracy" not in report.index
    assert report.loc["macro avg", "support"] == 4


def test_separate_evaluation_does_not_touch_baseline(reviews):
    """Evaluating other predictions must not change the supplied ones."""
    before = reviews.copy()
    perfect = evaluate_predictions(reviews["reference_label"], reviews["reference_label"])
    assert perfect.accuracy == 1.0
    pd.testing.assert_frame_equal(reviews, before)
    assert evaluate_baseline(reviews).accuracy == pytest.approx(0.50)


def test_mismatched_lengths_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions(["Mixed"], ["Mixed", "Positive"])


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        evaluate_predictions([], [])


def test_invalid_label_in_csv_rejected(tmp_path):
    path = tmp_path / "reviews.csv"
    path.write_text(
        "review_id,review_text,reference_label,supplied_llm_prediction\nR1,ok,Happy,Positive\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid"):
        load_reviews(path)
