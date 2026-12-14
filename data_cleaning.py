"""Part A - Data cleaning and sales analytics.

Pipeline (each step is a small function you can test on its own):

    load_orders()  ->  validate_orders()  ->  clean_orders()  ->  metrics
       read CSV         reject bad rows       fix text, infer     revenue, top
                                              missing categories  products, ...

No result is hardcoded: every number is calculated from the CSV.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import ORDERS_CSV

REQUIRED_COLUMNS = ["order_id", "product", "category", "qty", "unit_price"]
UNKNOWN_CATEGORY = "Unknown"

# Values stored in the "category_source" column, so the dashboard can explain
# where each category came from.
SOURCE_ORIGINAL = "source data"
SOURCE_INFERRED = "inferred"
SOURCE_UNKNOWN = "unknown - needs review"


class DataValidationError(ValueError):
    """Raised when the orders data has problems that make analysis unsafe."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        message = "Order data failed validation:\n- " + "\n- ".join(problems)
        super().__init__(message)


# --------------------------------------------------------------------- loading
def load_orders(path: str | Path = ORDERS_CSV) -> pd.DataFrame:
    """Read the orders CSV into a DataFrame.

    Everything is read as text first (dtype=str) so that we can validate
    numbers ourselves and give clear error messages.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Orders file not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=True)


# ------------------------------------------------------------------ validation
def _is_blank(value: object) -> bool:
    """True for NaN/None or a string that is only spaces."""
    return pd.isna(value) or str(value).strip() == ""


def validate_orders(df: pd.DataFrame) -> list[str]:
    """Check the raw data. Raise DataValidationError for fatal problems.

    Fatal problems (analysis would be wrong):
      * a required column is missing
      * an order_id is missing or duplicated
      * a product name is missing
      * qty is not a positive whole number
      * unit_price is not a number >= 0

    Returns a list of non-fatal warnings (e.g. missing category), which the
    cleaning step will try to fix.
    """
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError([f"Missing required column(s): {', '.join(missing_cols)}"])

    problems: list[str] = []
    warnings: list[str] = []

    order_ids = df["order_id"].astype("string").str.strip()
    for row_number, (_, row) in enumerate(df.iterrows(), start=2):  # row 1 = header
        label = f"Row {row_number}"
        if _is_blank(row["order_id"]):
            problems.append(f"{label}: order_id is missing.")
        else:
            label = f"Row {row_number} (order {str(row['order_id']).strip()})"

        if _is_blank(row["product"]):
            problems.append(f"{label}: product name is missing.")

        qty = pd.to_numeric(row["qty"], errors="coerce")
        if pd.isna(qty):
            problems.append(f"{label}: qty {row['qty']!r} is not a number.")
        elif qty <= 0:
            problems.append(f"{label}: qty must be positive, got {qty:g}.")
        elif qty != int(qty):
            problems.append(f"{label}: qty must be a whole number, got {qty:g}.")

        price = pd.to_numeric(row["unit_price"], errors="coerce")
        if pd.isna(price):
            problems.append(f"{label}: unit_price {row['unit_price']!r} is not a number.")
        elif price < 0:
            problems.append(f"{label}: unit_price cannot be negative, got {price:g}.")

        if _is_blank(row["category"]):
            warnings.append(f"{label}: category is missing (will try to infer it).")

    duplicated = order_ids[order_ids.duplicated() & order_ids.notna() & (order_ids != "")]
    for order_id in sorted(set(duplicated)):
        problems.append(f"order_id {order_id!r} appears more than once.")

    if problems:
        raise DataValidationError(problems)
    return warnings


# -------------------------------------------------------------------- cleaning
def standardize_text(value: object) -> str | None:
    """Trim spaces, collapse repeated spaces, and use Title Case.

    "  wireless   mouse " -> "Wireless Mouse";  "electronics" -> "Electronics".
    Blank values become None (meaning "missing").
    """
    if _is_blank(value):
        return None
    return " ".join(str(value).split()).title()


def infer_missing_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing categories ONLY when it is safe to do so.

    Rule: a missing category is filled from other rows of the same product,
    but only if all known (non-empty) categories for that product agree.
    Otherwise it becomes "Unknown" and the row is flagged for review.

    Adds explanation columns:
      original_category  - what the CSV contained (after cleaning)
      category_source    - "source data", "inferred" or "unknown - needs review"
      needs_review       - True if a human should check this row
      review_note        - plain-English reason
    """
    df = df.copy()
    df["original_category"] = df["category"]
    df["category_source"] = SOURCE_ORIGINAL
    df["needs_review"] = False
    df["review_note"] = ""

    # For every product, the set of distinct known categories.
    known = (
        df.dropna(subset=["category"])
        .groupby("product")["category"]
        .agg(lambda values: sorted(set(values)))
    )

    for index, row in df.iterrows():
        product = row["product"]
        product_categories = known.get(product, [])

        if row["category"] is not None and not pd.isna(row["category"]):
            if len(product_categories) > 1:
                # Known value, but this product has conflicting categories.
                df.at[index, "needs_review"] = True
                df.at[index, "review_note"] = (
                    f"Product '{product}' has conflicting categories: "
                    f"{', '.join(product_categories)}."
                )
            continue

        if len(product_categories) == 1:
            df.at[index, "category"] = product_categories[0]
            df.at[index, "category_source"] = SOURCE_INFERRED
            df.at[index, "review_note"] = (
                f"Category was missing. Inferred as '{product_categories[0]}' because every "
                f"other '{product}' order with a known category uses it. "
                "This is an inference, not confirmed source data."
            )
        else:
            reason = (
                "no other order of this product has a known category"
                if not product_categories
                else f"known categories conflict ({', '.join(product_categories)})"
            )
            df.at[index, "category"] = UNKNOWN_CATEGORY
            df.at[index, "category_source"] = SOURCE_UNKNOWN
            df.at[index, "needs_review"] = True
            df.at[index, "review_note"] = f"Category was missing and could not be inferred: {reason}."

    return df


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of already-validated raw orders, with revenue."""
    cleaned = pd.DataFrame(
        {
            "order_id": df["order_id"].astype(str).str.strip(),
            "product": df["product"].map(standardize_text),
            "category": df["category"].map(standardize_text),
            "qty": pd.to_numeric(df["qty"]).astype(int),
            "unit_price": pd.to_numeric(df["unit_price"]).astype(float),
        }
    )
    cleaned = infer_missing_categories(cleaned)
    cleaned["revenue"] = cleaned["qty"] * cleaned["unit_price"]
    return cleaned


def prepare_sales_data(path: str | Path = ORDERS_CSV) -> tuple[pd.DataFrame, list[str]]:
    """Convenience: load -> validate -> clean. Returns (cleaned_df, warnings)."""
    raw = load_orders(path)
    warnings = validate_orders(raw)
    return clean_orders(raw), warnings


# --------------------------------------------------------------------- metrics
def calculate_summary(df: pd.DataFrame) -> dict[str, float | int]:
    """Headline numbers: total revenue, number of orders, units sold."""
    return {
        "total_revenue": float(df["revenue"].sum()),
        "total_orders": int(df["order_id"].nunique()),
        "total_quantity": int(df["qty"].sum()),
    }


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Total revenue per category, highest first."""
    return (
        df.groupby("category", as_index=False)["revenue"]
        .sum()
        .sort_values(["revenue", "category"], ascending=[False, True])
        .reset_index(drop=True)
    )


def quantity_by_product(df: pd.DataFrame) -> pd.DataFrame:
    """Total units sold per product, highest first (ties broken by name)."""
    return (
        df.groupby("product", as_index=False)
        .agg(qty=("qty", "sum"), revenue=("revenue", "sum"))
        .sort_values(["qty", "product"], ascending=[False, True])
        .reset_index(drop=True)
    )


def top_products(df: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """The n best-selling products by quantity."""
    if n <= 0:
        raise ValueError("n must be a positive integer")
    return quantity_by_product(df).head(n)


if __name__ == "__main__":
    # Run "python data_cleaning.py" to see the results in the terminal.
    orders, notes = prepare_sales_data()
    print("Warnings:", *notes, sep="\n  ")
    print("\nCleaned orders:\n", orders[["order_id", "product", "category", "category_source", "qty", "unit_price", "revenue"]])
    print("\nSummary:", calculate_summary(orders))
    print("\nRevenue by category:\n", revenue_by_category(orders))
    print("\nTop 2 products:\n", top_products(orders))
