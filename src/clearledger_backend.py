"""
Core backend logic for the ClearLedger Personal Finance Coach.

This module intentionally contains only backend/data-science code.
It does not create any Streamlit UI components yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


DEFAULT_USER_ID = 1696
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


# Broad, user-facing spending taxonomy used by the mock LLM categorizer.
CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "Dining": [
        "restaurant",
        "fast food",
        "drinking places",
        "coffee",
        "eating places",
    ],
    "Groceries": [
        "grocery",
        "supermarket",
        "food stores",
        "wholesale clubs",
    ],
    "Transportation": [
        "service stations",
        "taxicabs",
        "transportation",
        "tolls",
        "bridge fees",
        "automotive",
        "railways",
        "motor freight",
    ],
    "Utilities": [
        "utilities",
        "telecommunication",
        "cable",
        "postal services",
    ],
    "Healthcare": [
        "medical",
        "dentists",
        "doctors",
        "physicians",
        "drug stores",
        "pharmacies",
        "chiropractors",
    ],
    "Entertainment": [
        "amusement",
        "motion picture",
        "digital goods",
        "betting",
        "sports",
        "theatrical",
        "media",
        "books",
        "apps",
    ],
    "Shopping": [
        "department stores",
        "discount stores",
        "shoe stores",
        "cosmetic stores",
        "hardware stores",
        "furnishing stores",
        "clothing stores",
        "antique shops",
        "artist supply",
        "book stores",
    ],
    "Home": [
        "lumber and building materials",
        "home furnishing",
        "cleaning and maintenance",
        "laundry",
        "gardening supplies",
    ],
    "Travel": [
        "travel agencies",
        "lodging",
        "hotels",
        "motels",
        "resorts",
    ],
    "Financial Services": [
        "money transfer",
        "insurance",
    ],
}


# Categories that are usually easier to cut back on.
# Higher values indicate a category is a better candidate for reduction suggestions.
CATEGORY_CONTROLLABILITY: dict[str, float] = {
    "Dining": 1.00,
    "Entertainment": 0.95,
    "Shopping": 0.90,
    "Travel": 0.85,
    "Groceries": 0.60,
    "Transportation": 0.45,
    "Home": 0.35,
    "Utilities": 0.20,
    "Healthcare": 0.15,
    "Financial Services": 0.10,
    "Miscellaneous": 0.50,
}


NON_DISCRETIONARY_CATEGORIES = {
    "Utilities",
    "Healthcare",
    "Financial Services",
}


@dataclass
class UserFinancialData:
    """Container for the filtered, user-specific input datasets."""

    user_id: int
    user_profile: pd.Series
    cards: pd.DataFrame
    transactions: pd.DataFrame
    mcc_codes: dict[str, str]


class DataValidationError(ValueError):
    """Raised when the user-specific finance data fails validation checks."""


def _parse_currency_value(value: Any) -> float:
    """Convert currency-like text into a floating-point number."""
    if pd.isna(value):
        return np.nan

    cleaned = str(value).replace("$", "").replace(",", "").strip()
    return float(cleaned) if cleaned else np.nan


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def collect_user_data_validation_issues(user_data: UserFinancialData) -> list[str]:
    """
    Inspect user-scoped input data and return any integrity issues that should
    block downstream analytics or model training.

    The function is intentionally lightweight and deterministic so it can be
    reused in both production code and unit tests.
    """
    issues: list[str] = []

    required_profile_fields = {
        "id",
        "yearly_income_value",
        "monthly_discretionary_limit_value",
    }
    for field in required_profile_fields:
        if field not in user_data.user_profile.index:
            issues.append(f"user_profile is missing required field '{field}'.")
        elif pd.isna(user_data.user_profile[field]):
            issues.append(f"user_profile field '{field}' contains a missing value.")

    if "monthly_discretionary_limit_value" in user_data.user_profile.index:
        limit_value = user_data.user_profile["monthly_discretionary_limit_value"]
        if not pd.isna(limit_value) and float(limit_value) <= 0:
            issues.append("monthly_discretionary_limit_value must be greater than zero.")

    if user_data.cards.empty:
        issues.append("No card records were found for the selected user.")
    else:
        required_card_columns = {"client_id", "credit_limit_value"}
        missing_card_columns = required_card_columns - set(user_data.cards.columns)
        if missing_card_columns:
            issues.append(
                "cards data is missing required columns: "
                + ", ".join(sorted(missing_card_columns))
            )
        elif user_data.cards["credit_limit_value"].isna().any():
            issues.append("cards data contains missing credit_limit_value entries.")

    if user_data.transactions.empty:
        issues.append("No transactions were found for the selected user.")
    else:
        required_transaction_columns = {
            "client_id",
            "date",
            "amount_value",
            "mcc",
            "mcc_description",
            "transaction_date",
            "year_month",
        }
        missing_txn_columns = required_transaction_columns - set(user_data.transactions.columns)
        if missing_txn_columns:
            issues.append(
                "transactions data is missing required columns: "
                + ", ".join(sorted(missing_txn_columns))
            )
        else:
            if user_data.transactions["amount_value"].isna().any():
                issues.append("transactions data contains missing amount_value entries.")
            if user_data.transactions["date"].isna().any():
                issues.append("transactions data contains missing parsed date entries.")
            if user_data.transactions["mcc_description"].isna().any():
                issues.append("transactions data contains missing mcc_description entries.")

    if not isinstance(user_data.mcc_codes, dict) or not user_data.mcc_codes:
        issues.append("mcc_codes lookup is empty or malformed.")

    return issues


def validate_user_financial_data(user_data: UserFinancialData) -> None:
    """
    Validate loaded user-specific finance data.

    Raises:
        DataValidationError: if blocking data integrity issues are detected.
    """
    issues = collect_user_data_validation_issues(user_data)
    if issues:
        raise DataValidationError(" | ".join(issues))


def load_user_financial_data(
    user_id: int = DEFAULT_USER_ID,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    validate: bool = True,
) -> UserFinancialData:
    """
    Load ClearLedger source datasets and filter them for one specific user.

    The function also performs light preprocessing so downstream functions can
    work with typed dates, numeric amounts, and MCC descriptions immediately.
    """
    data_dir = Path(data_dir)

    transactions = pd.read_csv(data_dir / "transactions.csv", parse_dates=["date"])
    users = pd.read_csv(data_dir / "users.csv")
    cards = pd.read_csv(data_dir / "cards.csv")
    mcc_codes = _load_json(data_dir / "mcc_codes.json")

    user_profile_df = users.loc[users["id"] == user_id].copy()
    if user_profile_df.empty:
        raise ValueError(f"User id {user_id} was not found in users.csv.")

    user_profile = user_profile_df.iloc[0].copy()
    user_profile["per_capita_income_value"] = _parse_currency_value(
        user_profile["per_capita_income"]
    )
    user_profile["yearly_income_value"] = _parse_currency_value(
        user_profile["yearly_income"]
    )
    user_profile["total_debt_value"] = _parse_currency_value(user_profile["total_debt"])
    user_profile["monthly_discretionary_limit_value"] = _parse_currency_value(
        user_profile["monthly_discretionary_limits"]
    )

    user_cards = cards.loc[cards["client_id"] == user_id].copy()
    user_cards["credit_limit_value"] = user_cards["credit_limit"].map(_parse_currency_value)
    user_cards["acct_open_date"] = pd.to_datetime(
        user_cards["acct_open_date"], format="%m/%Y", errors="coerce"
    )

    user_transactions = transactions.loc[transactions["client_id"] == user_id].copy()
    user_transactions["amount_value"] = user_transactions["amount"].map(_parse_currency_value)
    user_transactions["mcc"] = user_transactions["mcc"].astype(str)
    user_transactions["mcc_description"] = user_transactions["mcc"].map(
        lambda code: mcc_codes.get(str(code), "Unknown MCC")
    )
    user_transactions["transaction_date"] = user_transactions["date"].dt.normalize()
    user_transactions["year_month"] = user_transactions["date"].dt.to_period("M")

    user_data = UserFinancialData(
        user_id=user_id,
        user_profile=user_profile,
        cards=user_cards,
        transactions=user_transactions,
        mcc_codes=mcc_codes,
    )

    if validate:
        validate_user_financial_data(user_data)

    return user_data


def _categorize_from_mcc_description(mcc_description: str) -> tuple[str, float, str]:
    """
    Heuristic stand-in for an LLM categorization response.

    A real LLM implementation would use a prompt with transaction context.
    This mock keeps the interface stable while remaining deterministic.
    """
    normalized_description = str(mcc_description).strip().lower()

    for category, keywords in CATEGORY_KEYWORDS.items():
        for keyword in keywords:
            if keyword in normalized_description:
                rationale = (
                    f"Matched MCC description '{mcc_description}' to category "
                    f"'{category}' using keyword '{keyword}'."
                )
                confidence = 0.90 if normalized_description == keyword else 0.75
                return category, confidence, rationale

    return (
        "Miscellaneous",
        0.55,
        f"No strong keyword match found for MCC description '{mcc_description}'.",
    )


def mock_llm_categorize_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Add mock LLM-based categories to the transaction history.

    This function enriches each transaction with:
    - `spending_category`
    - `category_confidence`
    - `categorization_rationale`
    - `is_discretionary`
    """
    categorized = transactions.copy()

    categories: list[str] = []
    confidences: list[float] = []
    rationales: list[str] = []

    for mcc_description in categorized["mcc_description"].fillna("Unknown MCC"):
        category, confidence, rationale = _categorize_from_mcc_description(mcc_description)
        categories.append(category)
        confidences.append(confidence)
        rationales.append(rationale)

    categorized["spending_category"] = categories
    categorized["category_confidence"] = confidences
    categorized["categorization_rationale"] = rationales
    categorized["is_discretionary"] = ~categorized["spending_category"].isin(
        NON_DISCRETIONARY_CATEGORIES
    )

    return categorized


def _ensure_categorized_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Guarantee that downstream functions receive categorized transactions."""
    required_columns = {
        "spending_category",
        "category_confidence",
        "categorization_rationale",
        "is_discretionary",
    }

    if required_columns.issubset(transactions.columns):
        return transactions.copy()

    return mock_llm_categorize_transactions(transactions)


def _build_monthly_training_frame(
    transactions: pd.DataFrame,
    monthly_limit: float,
) -> pd.DataFrame:
    """
    Build a daily training frame for learning how quickly the user reaches
    their monthly discretionary spending limit.

    Each row represents the state of the month as of a specific day.
    """
    categorized = _ensure_categorized_transactions(transactions)
    discretionary = categorized.loc[
        categorized["is_discretionary"] & categorized["amount_value"].notna()
    ].copy()

    if discretionary.empty:
        raise ValueError("No discretionary transactions were available for training.")

    daily = (
        discretionary.groupby(["year_month", "transaction_date"], as_index=False)
        .agg(
            daily_spend=("amount_value", "sum"),
            txn_count=("amount_value", "size"),
            active_categories=("spending_category", "nunique"),
        )
        .sort_values(["year_month", "transaction_date"])
    )

    training_frames: list[pd.DataFrame] = []

    for year_month, month_df in daily.groupby("year_month"):
        month_start = pd.Timestamp(year_month.start_time).normalize()
        month_end = pd.Timestamp(year_month.end_time).normalize()
        all_days = pd.date_range(month_start, month_end, freq="D")

        month_df = (
            month_df[["transaction_date", "daily_spend", "txn_count", "active_categories"]]
            .set_index("transaction_date")
            .reindex(all_days, fill_value=0)
            .rename_axis("transaction_date")
            .reset_index()
        )

        month_df["year_month"] = year_month
        month_df["daily_spend"] = month_df["daily_spend"].astype(float)
        month_df["txn_count"] = month_df["txn_count"].astype(int)
        month_df["active_categories"] = month_df["active_categories"].astype(int)
        month_df["cumulative_spend"] = month_df["daily_spend"].cumsum()
        month_df["day_of_month"] = month_df["transaction_date"].dt.day
        month_df["days_in_month"] = month_end.day
        month_df["days_remaining_in_month"] = (
            month_df["days_in_month"] - month_df["day_of_month"]
        )
        month_df["avg_daily_spend_so_far"] = (
            month_df["cumulative_spend"] / month_df["day_of_month"]
        )
        month_df["rolling_3d_spend"] = (
            month_df["daily_spend"].rolling(window=3, min_periods=1).sum()
        )
        month_df["rolling_7d_spend"] = (
            month_df["daily_spend"].rolling(window=7, min_periods=1).sum()
        )
        month_df["cumulative_txn_count"] = month_df["txn_count"].cumsum()
        month_df["pct_of_limit_used"] = month_df["cumulative_spend"] / monthly_limit
        month_df["hit_limit_this_month"] = int(
            (month_df["cumulative_spend"] >= monthly_limit).any()
        )

        hit_mask = month_df["cumulative_spend"] >= monthly_limit

        if hit_mask.any():
            hit_date = month_df.loc[hit_mask, "transaction_date"].iloc[0]
            month_df["target_days_remaining"] = (
                hit_date - month_df["transaction_date"]
            ).dt.days.clip(lower=0)
            month_df = month_df.loc[month_df["transaction_date"] <= hit_date].copy()
        else:
            month_df["target_days_remaining"] = (
                month_end - month_df["transaction_date"]
            ).dt.days

        training_frames.append(month_df)

    training_frame = pd.concat(training_frames, ignore_index=True)

    # Keep only the model-ready columns plus the target/period identifiers.
    return training_frame[
        [
            "year_month",
            "transaction_date",
            "day_of_month",
            "days_in_month",
            "days_remaining_in_month",
            "daily_spend",
            "cumulative_spend",
            "avg_daily_spend_so_far",
            "rolling_3d_spend",
            "rolling_7d_spend",
            "txn_count",
            "cumulative_txn_count",
            "active_categories",
            "pct_of_limit_used",
            "hit_limit_this_month",
            "target_days_remaining",
        ]
    ]


def train_discretionary_limit_regression_model(
    transactions: pd.DataFrame,
    monthly_limit: float,
) -> dict[str, Any]:
    """
    Train a scikit-learn regression model that predicts the number of days
    remaining before the user reaches their monthly discretionary limit.

    The model is trained only on the selected user's history.
    """
    if monthly_limit <= 0:
        raise ValueError("monthly_limit must be a positive number.")

    training_frame = _build_monthly_training_frame(transactions, monthly_limit)
    unique_months = sorted(training_frame["year_month"].unique())

    if len(unique_months) < 6:
        raise ValueError(
            "At least 6 months of history are required to train a stable regression model."
        )

    split_index = max(1, int(len(unique_months) * 0.8))
    train_months = unique_months[:split_index]
    test_months = unique_months[split_index:]

    feature_columns = [
        "day_of_month",
        "days_in_month",
        "days_remaining_in_month",
        "daily_spend",
        "cumulative_spend",
        "avg_daily_spend_so_far",
        "rolling_3d_spend",
        "rolling_7d_spend",
        "txn_count",
        "cumulative_txn_count",
        "active_categories",
        "pct_of_limit_used",
        "hit_limit_this_month",
    ]

    train_mask = training_frame["year_month"].isin(train_months)
    test_mask = training_frame["year_month"].isin(test_months)

    X_train = training_frame.loc[train_mask, feature_columns]
    y_train = training_frame.loc[train_mask, "target_days_remaining"]
    X_test = training_frame.loc[test_mask, feature_columns]
    y_test = training_frame.loc[test_mask, "target_days_remaining"]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=2,
        random_state=42,
    )
    model.fit(X_train, y_train)

    evaluation: dict[str, float | None] = {
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
        "mae": None,
        "r2": None,
    }

    if not X_test.empty:
        predictions = model.predict(X_test)
        evaluation["mae"] = float(mean_absolute_error(y_test, predictions))
        evaluation["r2"] = float(r2_score(y_test, predictions))

    return {
        "model": model,
        "feature_columns": feature_columns,
        "training_frame": training_frame,
        "evaluation": evaluation,
        "monthly_limit": monthly_limit,
        "train_months": train_months,
        "test_months": test_months,
    }


def _build_current_month_snapshot(
    transactions: pd.DataFrame,
    monthly_limit: float,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build a single-row feature snapshot for the most recent prediction date."""
    categorized = _ensure_categorized_transactions(transactions)
    discretionary = categorized.loc[
        categorized["is_discretionary"] & categorized["amount_value"].notna()
    ].copy()

    if discretionary.empty:
        raise ValueError("No discretionary transactions were available for prediction.")

    as_of_date = pd.Timestamp(as_of_date or discretionary["transaction_date"].max()).normalize()
    current_month = as_of_date.to_period("M")

    month_txns = discretionary.loc[
        (discretionary["year_month"] == current_month)
        & (discretionary["transaction_date"] <= as_of_date)
    ].copy()

    if month_txns.empty:
        raise ValueError(f"No transactions found for prediction date {as_of_date.date()}.")

    month_start = pd.Timestamp(current_month.start_time).normalize()
    month_end = pd.Timestamp(current_month.end_time).normalize()
    all_days = pd.date_range(month_start, as_of_date, freq="D")

    daily = (
        month_txns.groupby("transaction_date", as_index=False)
        .agg(
            daily_spend=("amount_value", "sum"),
            txn_count=("amount_value", "size"),
            active_categories=("spending_category", "nunique"),
        )
        .set_index("transaction_date")
        .reindex(all_days, fill_value=0)
        .rename_axis("transaction_date")
        .reset_index()
    )

    daily["daily_spend"] = daily["daily_spend"].astype(float)
    daily["txn_count"] = daily["txn_count"].astype(int)
    daily["active_categories"] = daily["active_categories"].astype(int)
    daily["cumulative_spend"] = daily["daily_spend"].cumsum()
    daily["day_of_month"] = daily["transaction_date"].dt.day
    daily["days_in_month"] = month_end.day
    daily["days_remaining_in_month"] = daily["days_in_month"] - daily["day_of_month"]
    daily["avg_daily_spend_so_far"] = daily["cumulative_spend"] / daily["day_of_month"]
    daily["rolling_3d_spend"] = daily["daily_spend"].rolling(3, min_periods=1).sum()
    daily["rolling_7d_spend"] = daily["daily_spend"].rolling(7, min_periods=1).sum()
    daily["cumulative_txn_count"] = daily["txn_count"].cumsum()
    daily["pct_of_limit_used"] = daily["cumulative_spend"] / monthly_limit
    daily["hit_limit_this_month"] = int((daily["cumulative_spend"] >= monthly_limit).any())

    return daily.tail(1).copy()


def predict_days_remaining_before_limit_hit(
    model_bundle: dict[str, Any],
    transactions: pd.DataFrame,
    as_of_date: pd.Timestamp | None = None,
) -> dict[str, Any]:
    """
    Predict the number of days remaining before the user hits the
    monthly discretionary limit.
    """
    monthly_limit = float(model_bundle["monthly_limit"])
    snapshot = _build_current_month_snapshot(transactions, monthly_limit, as_of_date)
    feature_columns = model_bundle["feature_columns"]
    model = model_bundle["model"]

    predicted_days_remaining = float(
        max(model.predict(snapshot[feature_columns])[0], 0.0)
    )

    current_spend = float(snapshot["cumulative_spend"].iloc[0])
    prediction_date = pd.Timestamp(snapshot["transaction_date"].iloc[0]).normalize()
    predicted_hit_date = prediction_date + pd.Timedelta(days=round(predicted_days_remaining))

    return {
        "prediction_date": prediction_date,
        "predicted_days_remaining": round(predicted_days_remaining, 2),
        "predicted_hit_date": predicted_hit_date,
        "current_discretionary_spend": round(current_spend, 2),
        "monthly_limit": round(monthly_limit, 2),
        "remaining_budget": round(monthly_limit - current_spend, 2),
        "pct_of_limit_used": round(float(snapshot["pct_of_limit_used"].iloc[0]), 4),
    }


def generate_ranked_spending_reduction_suggestions(
    transactions: pd.DataFrame,
    monthly_limit: float,
    top_n: int = 5,
    lookback_months: int = 3,
) -> pd.DataFrame:
    """
    Generate ranked, category-level spending reduction suggestions.

    The ranking blends:
    - average recent monthly spend
    - latest month spending pace
    - a category controllability score
    """
    categorized = _ensure_categorized_transactions(transactions)
    discretionary = categorized.loc[
        categorized["is_discretionary"] & categorized["amount_value"].notna()
    ].copy()

    if discretionary.empty:
        raise ValueError("No discretionary transactions were available for suggestions.")

    available_months = sorted(discretionary["year_month"].unique())
    recent_months = available_months[-lookback_months:]
    latest_month = available_months[-1]

    recent = discretionary.loc[discretionary["year_month"].isin(recent_months)].copy()

    monthly_totals = (
        recent.groupby(["year_month", "spending_category"], as_index=False)
        .agg(
            category_spend=("amount_value", "sum"),
            txn_count=("amount_value", "size"),
            avg_ticket=("amount_value", "mean"),
        )
    )

    category_summary = (
        monthly_totals.groupby("spending_category", as_index=False)
        .agg(
            avg_monthly_spend=("category_spend", "mean"),
            avg_monthly_txn_count=("txn_count", "mean"),
            avg_transaction_size=("avg_ticket", "mean"),
        )
    )

    latest_month_spend = (
        monthly_totals.loc[monthly_totals["year_month"] == latest_month, [
            "spending_category",
            "category_spend",
        ]]
        .rename(columns={"category_spend": "latest_month_spend"})
    )

    suggestions = category_summary.merge(
        latest_month_spend,
        on="spending_category",
        how="left",
    ).fillna({"latest_month_spend": 0.0})

    total_recent_spend = float(suggestions["avg_monthly_spend"].sum())
    current_month_total = float(suggestions["latest_month_spend"].sum())

    suggestions["spend_share"] = np.where(
        total_recent_spend > 0,
        suggestions["avg_monthly_spend"] / total_recent_spend,
        0.0,
    )
    suggestions["pace_ratio"] = np.where(
        suggestions["avg_monthly_spend"] > 0,
        suggestions["latest_month_spend"] / suggestions["avg_monthly_spend"],
        0.0,
    )
    suggestions["controllability_score"] = suggestions["spending_category"].map(
        CATEGORY_CONTROLLABILITY
    ).fillna(CATEGORY_CONTROLLABILITY["Miscellaneous"])

    # Higher-spend, easier-to-control, and accelerating categories should rank first.
    suggestions["priority_score"] = (
        suggestions["avg_monthly_spend"]
        * suggestions["controllability_score"]
        * (1 + suggestions["pace_ratio"])
    )

    suggestions["suggested_reduction_pct"] = (
        0.08 + 0.22 * suggestions["controllability_score"]
    ).clip(upper=0.30)
    suggestions["potential_monthly_savings"] = (
        suggestions["avg_monthly_spend"] * suggestions["suggested_reduction_pct"]
    )

    overspend_gap = max(current_month_total - monthly_limit, 0.0)
    suggestions["overspend_gap_share"] = np.where(
        overspend_gap > 0,
        suggestions["potential_monthly_savings"] / overspend_gap,
        0.0,
    )

    suggestions["recommendation"] = suggestions.apply(
        lambda row: (
            f"Target {row['spending_category']} for a ~{row['suggested_reduction_pct']:.0%} "
            f"trim, worth about ${row['potential_monthly_savings']:.0f} per month. "
            f"This category represents {row['spend_share']:.0%} of recent discretionary spend "
            f"with a pace ratio of {row['pace_ratio']:.2f}."
        ),
        axis=1,
    )

    suggestions = suggestions.sort_values(
        by=["priority_score", "avg_monthly_spend"],
        ascending=False,
    ).reset_index(drop=True)

    suggestions.insert(0, "rank", suggestions.index + 1)

    return suggestions.head(top_n)[
        [
            "rank",
            "spending_category",
            "avg_monthly_spend",
            "latest_month_spend",
            "avg_monthly_txn_count",
            "avg_transaction_size",
            "suggested_reduction_pct",
            "potential_monthly_savings",
            "priority_score",
            "overspend_gap_share",
            "recommendation",
        ]
    ]


def build_user_finance_backend_snapshot(
    user_id: int = DEFAULT_USER_ID,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> dict[str, Any]:
    """
    Convenience helper that runs the complete backend flow for a single user:
    data load, categorization, model training, prediction, and suggestions.
    """
    user_data = load_user_financial_data(user_id=user_id, data_dir=data_dir)
    categorized_transactions = mock_llm_categorize_transactions(user_data.transactions)
    monthly_limit = float(user_data.user_profile["monthly_discretionary_limit_value"])

    model_bundle = train_discretionary_limit_regression_model(
        categorized_transactions,
        monthly_limit,
    )
    latest_prediction = predict_days_remaining_before_limit_hit(
        model_bundle,
        categorized_transactions,
    )
    suggestions = generate_ranked_spending_reduction_suggestions(
        categorized_transactions,
        monthly_limit,
    )

    return {
        "user_profile": user_data.user_profile,
        "cards": user_data.cards,
        "transactions": categorized_transactions,
        "monthly_limit": monthly_limit,
        "model_bundle": model_bundle,
        "latest_prediction": latest_prediction,
        "suggestions": suggestions,
    }


__all__ = [
    "DEFAULT_USER_ID",
    "DataValidationError",
    "UserFinancialData",
    "build_user_finance_backend_snapshot",
    "collect_user_data_validation_issues",
    "generate_ranked_spending_reduction_suggestions",
    "load_user_financial_data",
    "mock_llm_categorize_transactions",
    "predict_days_remaining_before_limit_hit",
    "train_discretionary_limit_regression_model",
    "validate_user_financial_data",
]
