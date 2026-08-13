from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.clearledger_backend import (
    DataValidationError,
    collect_user_data_validation_issues,
    load_user_financial_data,
    validate_user_financial_data,
)


def _write_mock_source_files(
    base_dir: Path,
    monthly_discretionary_limits: str = "$2,100 ",
) -> Path:
    """Create a fully self-contained mock dataset on disk for ingestion tests."""
    transactions = pd.DataFrame(
        [
            {
                "id": 1,
                "date": "2024-01-03 10:00:00",
                "client_id": 1696,
                "card_id": 9001,
                "amount": "$45.10",
                "use_chip": "Swipe Transaction",
                "merchant_id": 1001,
                "merchant_city": "Boston",
                "merchant_state": "MA",
                "zip": 2110,
                "mcc": 5411,
                "errors": "",
            },
            {
                "id": 2,
                "date": "2024-01-11 15:45:00",
                "client_id": 1696,
                "card_id": 9001,
                "amount": "$120.00",
                "use_chip": "Online Transaction",
                "merchant_id": 1002,
                "merchant_city": "Boston",
                "merchant_state": "MA",
                "zip": 2111,
                "mcc": 5812,
                "errors": "",
            },
            {
                "id": 3,
                "date": "2024-01-12 08:15:00",
                "client_id": 2000,
                "card_id": 9002,
                "amount": "$999.00",
                "use_chip": "Swipe Transaction",
                "merchant_id": 1003,
                "merchant_city": "Seattle",
                "merchant_state": "WA",
                "zip": 98101,
                "mcc": 4900,
                "errors": "",
            },
        ]
    )
    users = pd.DataFrame(
        [
            {
                "id": 1696,
                "current_age": 42,
                "retirement_age": 65,
                "birth_year": 1982,
                "birth_month": 6,
                "gender": "Female",
                "address": "123 Test Ave",
                "latitude": 42.36,
                "longitude": -71.06,
                "per_capita_income": "$30,000 ",
                "yearly_income": "$78,000 ",
                "total_debt": "$10,500 ",
                "credit_score": 720,
                "num_credit_cards": 2,
                "monthly_discretionary_limits": monthly_discretionary_limits,
            },
            {
                "id": 2000,
                "current_age": 30,
                "retirement_age": 65,
                "birth_year": 1994,
                "birth_month": 2,
                "gender": "Male",
                "address": "456 Other Rd",
                "latitude": 47.61,
                "longitude": -122.33,
                "per_capita_income": "$20,000 ",
                "yearly_income": "$55,000 ",
                "total_debt": "$7,000 ",
                "credit_score": 700,
                "num_credit_cards": 1,
                "monthly_discretionary_limits": "$1,500 ",
            },
        ]
    )
    cards = pd.DataFrame(
        [
            {
                "id": 9001,
                "client_id": 1696,
                "card_brand": "Visa",
                "card_type": "Credit",
                "card_number": "4111111111111111",
                "expires": "12/2030",
                "cvv": 321,
                "has_chip": "YES",
                "num_cards_issued": 1,
                "credit_limit": "$9500",
                "acct_open_date": "01/2020",
                "year_pin_last_changed": 2020,
                "card_on_dark_web": "No",
            },
            {
                "id": 9002,
                "client_id": 2000,
                "card_brand": "Mastercard",
                "card_type": "Debit",
                "card_number": "5555555555554444",
                "expires": "07/2029",
                "cvv": 123,
                "has_chip": "YES",
                "num_cards_issued": 1,
                "credit_limit": "$3200",
                "acct_open_date": "05/2021",
                "year_pin_last_changed": 2021,
                "card_on_dark_web": "No",
            },
        ]
    )
    mcc_codes = {
        "5411": "Grocery Stores, Supermarkets",
        "5812": "Eating Places and Restaurants",
        "4900": "Utilities - Electric, Gas, Water, Sanitary",
    }

    transactions.to_csv(base_dir / "transactions.csv", index=False)
    users.to_csv(base_dir / "users.csv", index=False)
    cards.to_csv(base_dir / "cards.csv", index=False)
    (base_dir / "mcc_codes.json").write_text(json.dumps(mcc_codes), encoding="utf-8")
    return base_dir


def test_load_user_financial_data_filters_and_parses_mock_files(tmp_path: Path) -> None:
    data_dir = _write_mock_source_files(tmp_path)

    user_data = load_user_financial_data(user_id=1696, data_dir=data_dir)

    assert user_data.user_id == 1696
    assert int(user_data.user_profile["id"]) == 1696
    assert float(user_data.user_profile["monthly_discretionary_limit_value"]) == 2100.0
    assert len(user_data.cards) == 1
    assert len(user_data.transactions) == 2
    assert user_data.transactions["client_id"].eq(1696).all()
    assert user_data.transactions["amount_value"].tolist() == [45.10, 120.00]
    assert (
        user_data.transactions["mcc_description"].tolist()
        == ["Grocery Stores, Supermarkets", "Eating Places and Restaurants"]
    )
    assert str(user_data.transactions["year_month"].iloc[0]) == "2024-01"


def test_validation_hooks_flag_missing_user_limit_in_mock_files(tmp_path: Path) -> None:
    data_dir = _write_mock_source_files(tmp_path, monthly_discretionary_limits="")

    user_data = load_user_financial_data(user_id=1696, data_dir=data_dir, validate=False)
    issues = collect_user_data_validation_issues(user_data)

    assert any(
        "monthly_discretionary_limit_value" in issue and "missing value" in issue
        for issue in issues
    )

    with pytest.raises(DataValidationError):
        validate_user_financial_data(user_data)


def test_load_user_financial_data_raises_when_validation_is_enabled(tmp_path: Path) -> None:
    data_dir = _write_mock_source_files(tmp_path, monthly_discretionary_limits="")

    with pytest.raises(DataValidationError):
        load_user_financial_data(user_id=1696, data_dir=data_dir, validate=True)
