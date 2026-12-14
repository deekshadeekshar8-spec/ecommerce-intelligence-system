"""Part C - Evaluating sentiment predictions with scikit-learn.

The BASELINE evaluation compares the supplied predictions
(column "supplied_llm_prediction" in reviews.csv) with the reference labels.
Those supplied predictions are never overwritten. A live Gemini evaluation,
if run, is calculated separately with the same functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from config import EVALUATION_LABEL_ORDER, REVIEWS_CSV, SENTIMENT_LABELS

REVIEW_COLUMNS = ["review_id", "review_text", "reference_label", "supplied_llm_prediction"]
BASELINE_PREDICTION_COLUMN = "supplied_llm_prediction"

SMALL_SAMPLE_WARNING = (
    "Only 4 examples are evaluated. That is far too few to judge how a model performs "
    "in general - one changed prediction moves accuracy by 25 percentage points."
)

# Human-written explanations of WHY specific supplied predictions are wrong.
# They are only displayed when the calculation actually finds the row incorrect.
ERROR_EXPLANATIONS: dict[str, str] = {
    "R1": (
        "Mixed vs Positive: the review has a positive statement ('Works fine') but also "
        "a significant problem (the battery died within a week). Both sides are present, "
        "so the correct label is Mixed, not Positive."
    ),
    "R4": (
        "Neutral vs Positive: 'It's okay, nothing special' is a mild, noncommittal opinion. "
        "It does not express clear satisfaction, so the correct label is Neutral."
    ),
}


@dataclass
class EvaluationResult:
    """All metrics for one set of predictions."""

    accuracy: float
    correct_count: int
    incorrect_count: int
    total: int
    labels: list[str]
    confusion_matrix: pd.DataFrame          # rows = reference, columns = predicted
    classification_report: pd.DataFrame    # precision / recall / f1 / support


def load_reviews(path: str | Path = REVIEWS_CSV) -> pd.DataFrame:
    """Load reviews.csv and check columns and labels."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Reviews file not found: {path}")
    df = pd.read_csv(path, dtype=str)

    missing = [c for c in REVIEW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"reviews.csv is missing column(s): {', '.join(missing)}")
    for column in ("reference_label", "supplied_llm_prediction"):
        df[column] = df[column].str.strip()
        bad = sorted(set(df[column].dropna()) - set(SENTIMENT_LABELS))
        if bad or df[column].isna().any():
            raise ValueError(f"Column '{column}' has invalid or missing labels: {bad or 'empty values'}")
    return df


def evaluate_predictions(
    reference: Sequence[str],
    predicted: Sequence[str],
    labels: list[str] | None = None,
) -> EvaluationResult:
    """Compare predictions with reference labels using scikit-learn."""
    labels = labels or EVALUATION_LABEL_ORDER
    reference, predicted = list(reference), list(predicted)
    if len(reference) != len(predicted):
        raise ValueError("reference and predicted must have the same length")
    if not reference:
        raise ValueError("Nothing to evaluate: no predictions supplied")

    total = len(reference)
    accuracy = float(accuracy_score(reference, predicted))
    correct = sum(r == p for r, p in zip(reference, predicted))

    matrix = confusion_matrix(reference, predicted, labels=labels)
    matrix_df = pd.DataFrame(
        matrix,
        index=pd.Index(labels, name="Reference label"),
        columns=pd.Index(labels, name="Predicted label"),
    )

    # zero_division=0: labels never predicted get precision 0 instead of a warning.
    report = classification_report(
        reference, predicted, labels=labels, output_dict=True, zero_division=0
    )
    # The "accuracy" entry is a single number, not a row of metrics; it is
    # reported separately, so drop it to avoid a misleading table row.
    report.pop("accuracy", None)
    report_df = pd.DataFrame(report).transpose()
    report_df["support"] = report_df["support"].astype(int)

    return EvaluationResult(
        accuracy=accuracy,
        correct_count=correct,
        incorrect_count=total - correct,
        total=total,
        labels=labels,
        confusion_matrix=matrix_df,
        classification_report=report_df,
    )


def prediction_details(reviews: pd.DataFrame, prediction_column: str = BASELINE_PREDICTION_COLUMN) -> pd.DataFrame:
    """Row-by-row table: review, reference, prediction, correct or not."""
    details = reviews[["review_id", "review_text", "reference_label", prediction_column]].copy()
    details = details.rename(columns={prediction_column: "prediction"})
    details["is_correct"] = details["reference_label"] == details["prediction"]
    return details


def incorrect_predictions(reviews: pd.DataFrame, prediction_column: str = BASELINE_PREDICTION_COLUMN) -> pd.DataFrame:
    """Only the wrong predictions, each with an explanation when available."""
    details = prediction_details(reviews, prediction_column)
    wrong = details[~details["is_correct"]].copy()
    wrong["why_incorrect"] = [
        ERROR_EXPLANATIONS.get(
            row.review_id,
            f"The reference label is {row.reference_label}, but the prediction was {row.prediction}.",
        )
        for row in wrong.itertuples()
    ]
    return wrong.reset_index(drop=True)


def evaluate_baseline(reviews: pd.DataFrame | None = None) -> EvaluationResult:
    """Evaluate the SUPPLIED predictions from reviews.csv (the baseline)."""
    reviews = load_reviews() if reviews is None else reviews
    return evaluate_predictions(reviews["reference_label"], reviews[BASELINE_PREDICTION_COLUMN])


if __name__ == "__main__":
    data = load_reviews()
    result = evaluate_baseline(data)
    print(f"Baseline accuracy: {result.accuracy:.0%} ({result.correct_count}/{result.total} correct)")
    print("\nConfusion matrix:\n", result.confusion_matrix)
    print("\nClassification report:\n", result.classification_report.round(2))
    print("\nIncorrect predictions:\n", incorrect_predictions(data)[["review_id", "reference_label", "prediction"]])
    print("\nNote:", SMALL_SAMPLE_WARNING)
