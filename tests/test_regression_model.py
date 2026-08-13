from __future__ import annotations

import pandas as pd
import pytest

from src.clearledger_backend import (
    predict_days_remaining_before_limit_hit,
    train_discretionary_limit_regression_model,
)


def _build_mock_categorized_transactions(month_count: int = 8) -> pd.DataFrame:
    """
    Build synthetic categorized transactions for regression tests.

    The dataset spans multiple months and already includes the categorization
    fields required by the model pipeline, so tests remain independent from
    the repo's real CSV files.
    """
    rows: list[dict[str, object]] = []
    base_period = pd.Period("2024-01", freq="M")
    spend_pattern = [80.0, 95.0, 110.0, 90.0, 105.0, 120.0, 85.0, 130.0]
    day_offsets = [1, 4, 8, 12, 16, 20, 24, 27]
    categories = [
        "Groceries",
        "Dining",
        "Transportation",
        "Shopping",
        "Entertainment",
        "Groceries",
        "Dining",
        "Shopping",
    ]

    for month_index in range(month_count):
        period = base_period + month_index
        month_start = pd.Timestamp(period.start_time).normalize()
        month_multiplier = 1 + (month_index * 0.04)

        for txn_index, (day_offset, base_spend, category) in enumerate(
            zip(day_offsets, spend_pattern, categories, strict=True)
        ):
            transaction_date = month_start + pd.Timedelta(days=day_offset)
            rows.append(
                {
                    "transaction_id": f"{period}-{txn_index}",
                    "date": transaction_date + pd.Timedelta(hours=12),
                    "transaction_date": transaction_date,
                    "year_month": period,
                    "amount_value": round(base_spend * month_multiplier, 2),
                    "spending_category": category,
                    "category_confidence": 0.92,
                    "categorization_rationale": f"Mock categorized as {category}",
                    "is_discretionary": True,
                    "mcc_description": f"Mock MCC for {category}",
                }
            )

    return pd.DataFrame(rows)


def test_train_regression_model_returns_expected_bundle_with_mock_data() -> None:
    transactions = _build_mock_categorized_transactions(month_count=8)
    monthly_limit = 700.0

    model_bundle = train_discretionary_limit_regression_model(transactions, monthly_limit)

    assert "model" in model_bundle
    assert "feature_columns" in model_bundle
    assert "training_frame" in model_bundle
    assert model_bundle["monthly_limit"] == monthly_limit
    assert len(model_bundle["feature_columns"]) > 0
    assert not model_bundle["training_frame"].empty
    assert model_bundle["evaluation"]["train_rows"] > 0


def test_predict_days_remaining_returns_non_negative_result_with_mock_data() -> None:
    transactions = _build_mock_categorized_transactions(month_count=8)
    monthly_limit = 700.0
    model_bundle = train_discretionary_limit_regression_model(transactions, monthly_limit)
    prediction_as_of_date = transactions["transaction_date"].max()

    prediction = predict_days_remaining_before_limit_hit(
        model_bundle=model_bundle,
        transactions=transactions,
        as_of_date=prediction_as_of_date,
    )

    assert prediction["prediction_date"] == prediction_as_of_date.normalize()
    assert prediction["monthly_limit"] == monthly_limit
    assert prediction["predicted_days_remaining"] >= 0
    assert isinstance(prediction["predicted_hit_date"], pd.Timestamp)
    assert "remaining_budget" in prediction


def test_train_regression_model_requires_enough_history() -> None:
    transactions = _build_mock_categorized_transactions(month_count=4)

    with pytest.raises(ValueError, match="At least 6 months of history"):
        train_discretionary_limit_regression_model(transactions, monthly_limit=700.0)
