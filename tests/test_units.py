import pytest
import pandas as pd

from api import range_warnings
from loan_data import add_features


def test_add_features_values():
    df = pd.DataFrame(
        {"LoanAmount": [100000.0], "Income": [50000.0], "InterestRate": [10.0]}
    )
    out = add_features(df)
    assert out["LoanToIncome"].iloc[0] == pytest.approx(2.0)
    assert out["AnnualInterestCost"].iloc[0] == pytest.approx(0.2)


def test_add_features_does_not_change():
    df = pd.DataFrame({"LoanAmount": [1.0], "Income": [2.0], "InterestRate": [3.0]})
    add_features(df)
    assert "LoanToIncome" not in df.columns


def test_range_warnings_empty_when_in_range():
    assert range_warnings({"Age": 30}, {"Age": [18.0, 69.0]}) == []


def test_range_warnings_flags_out_of_range():
    warnings = range_warnings({"Age": 85}, {"Age": [18.0, 69.0]})
    assert len(warnings) == 1
    assert "Age" in warnings[0]
