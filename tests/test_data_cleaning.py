"""Tests for data_cleaning.py (Part A)."""

from pathlib import Path

import pandas as pd
import pytest

from data_cleaning import (
    REQUIRED_COLUMNS,
    SOURCE_INFERRED,
    SOURCE_ORIGINAL,
    SOURCE_UNKNOWN,
    UNKNOWN_CATEGORY,
    DataValidationError,
    calculate_summary,
    clean_orders,
    load_orders,
    prepare_sales_data,
    revenue_by_category,
    standardize_text,
    top_products,
    validate_orders,
)


def write_csv(tmp_path: Path, text: str) -> Path:
    """Helper: write CSV text to a temporary file and return its path."""
    path = tmp_path / "orders.csv"
    path.write_text(text.strip() + "\n", encoding="utf-8")
    return path


@pytest.fixture
def cleaned():
    """The real project dataset, cleaned."""
    df, _warnings = prepare_sales_data()
    return df


# ----------------------------------------------------------------- loading
def test_csv_loads_with_required_columns():
    raw = load_orders()
    assert list(raw.columns) == REQUIRED_COLUMNS
    assert len(raw) == 5


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_orders("does_not_exist.csv")


# ------------------------------------------------------------ standardizing
@pytest.mark.parametrize(
    "raw, expected",
    [
        ("wireless mouse", "Wireless Mouse"),
        ("  Wireless   Mouse  ", "Wireless Mouse"),
        ("electronics", "Electronics"),
        ("ELECTRONICS", "Electronics"),
        ("", None),
        ("   ", None),
        (None, None),
    ],
)
def test_standardize_text(raw, expected):
    assert standardize_text(raw) == expected


def test_product_names_are_standardized(cleaned):
    assert sorted(cleaned["product"].unique()) == ["Desk Lamp", "Wireless Mouse", "Yoga Mat"]


def test_category_names_are_standardized(cleaned):
    assert sorted(cleaned["category"].unique()) == ["Electronics", "Fitness", "Home"]


# --------------------------------------------------------------- inference
def test_missing_category_is_inferred_and_documented(cleaned):
    row = cleaned.set_index("order_id").loc["O3"]
    assert row["category"] == "Fitness"
    assert row["category_source"] == SOURCE_INFERRED
    assert pd.isna(row["original_category"])  # the source really was empty
    assert "inference" in row["review_note"]
    # Rows that had a category keep "source data".
    others = cleaned[cleaned["order_id"] != "O3"]
    assert (others["category_source"] == SOURCE_ORIGINAL).all()


def test_conflicting_categories_are_not_inferred(tmp_path):
    path = write_csv(
        tmp_path,
        """
order_id,product,category,qty,unit_price
A1,Ball,Sports,1,10
A2,Ball,Toys,1,10
A3,Ball,,1,10
""",
    )
    df, _ = prepare_sales_data(path)
    row = df.set_index("order_id").loc["A3"]
    assert row["category"] == UNKNOWN_CATEGORY
    assert row["category_source"] == SOURCE_UNKNOWN
    assert bool(row["needs_review"]) is True
    assert "conflict" in row["review_note"]


def test_category_with_no_known_value_becomes_unknown(tmp_path):
    path = write_csv(
        tmp_path,
        """
order_id,product,category,qty,unit_price
A1,Kettle,,1,30
""",
    )
    df, _ = prepare_sales_data(path)
    assert df.loc[0, "category"] == UNKNOWN_CATEGORY
    assert bool(df.loc[0, "needs_review"]) is True


# ------------------------------------------------------------- calculations
def test_revenue_is_qty_times_price(cleaned):
    assert (cleaned["revenue"] == cleaned["qty"] * cleaned["unit_price"]).all()
    assert cleaned.set_index("order_id").loc["O1", "revenue"] == 60.0


def test_expected_summary(cleaned):
    summary = calculate_summary(cleaned)
    assert summary["total_revenue"] == 230.0
    assert summary["total_orders"] == 5
    assert summary["total_quantity"] == 13


def test_expected_category_revenue(cleaned):
    by_category = revenue_by_category(cleaned).set_index("category")["revenue"].to_dict()
    assert by_category == {"Electronics": 100.0, "Fitness": 105.0, "Home": 25.0}


def test_expected_top_two_products(cleaned):
    top = top_products(cleaned, n=2)
    assert list(top["product"]) == ["Yoga Mat", "Wireless Mouse"]
    assert list(top["qty"]) == [7, 5]


def test_top_products_rejects_bad_n(cleaned):
    with pytest.raises(ValueError):
        top_products(cleaned, n=0)


# --------------------------------------------------------------- validation
def make_raw(**overrides) -> pd.DataFrame:
    """One valid raw row, with selected fields overridden."""
    row = {"order_id": "X1", "product": "Pen", "category": "Office", "qty": "1", "unit_price": "2.0"}
    row.update(overrides)
    return pd.DataFrame([row], dtype=object)


@pytest.mark.parametrize("bad_qty", ["0", "-3", "abc", "1.5", None])
def test_invalid_quantities_are_rejected(bad_qty):
    with pytest.raises(DataValidationError) as error:
        validate_orders(make_raw(qty=bad_qty))
    assert "qty" in str(error.value)


@pytest.mark.parametrize("bad_price", ["-1", "free", None])
def test_invalid_prices_are_rejected(bad_price):
    with pytest.raises(DataValidationError) as error:
        validate_orders(make_raw(unit_price=bad_price))
    assert "unit_price" in str(error.value)


def test_zero_price_is_allowed():
    assert validate_orders(make_raw(unit_price="0")) == []


def test_missing_order_id_is_rejected():
    with pytest.raises(DataValidationError, match="order_id is missing"):
        validate_orders(make_raw(order_id=" "))


def test_duplicate_order_id_is_rejected():
    raw = pd.concat([make_raw(), make_raw()], ignore_index=True)
    with pytest.raises(DataValidationError, match="more than once"):
        validate_orders(raw)


def test_missing_column_is_rejected():
    with pytest.raises(DataValidationError, match="Missing required column"):
        validate_orders(make_raw().drop(columns=["unit_price"]))


def test_missing_category_produces_warning_not_error():
    warnings = validate_orders(make_raw(category=None))
    assert len(warnings) == 1 and "category is missing" in warnings[0]


def test_clean_does_not_modify_input():
    raw = load_orders()
    before = raw.copy()
    clean_orders(raw)
    pd.testing.assert_frame_equal(raw, before)
