import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

CREATE_PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    request JSONB NOT NULL,
    probability DOUBLE PRECISION NOT NULL,
    predicted BOOLEAN NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    model_trained_at TEXT NOT NULL,
    warnings JSONB NOT NULL DEFAULT '[]'
)
"""


def init_prediction_table() -> None:
    with get_engine().begin() as conn:
        conn.execute(text(CREATE_PREDICTIONS))


def log_prediction(
    request: dict,
    probability: float,
    predicted: bool,
    threshold: float,
    model_trained_at: str,
    warnings: list[str],
) -> None:
    with get_engine().begin() as conn:
        conn.execute(
            text("""INSERT INTO predictions
            (request, probability, predicted, threshold, model_trained_at, warnings)
            VALUES(CAST(:request AS JSONB), :probability, :predicted, :threshold, :trained_at, CAST(:warnings AS JSONB))"""),
            {
                "request": json.dumps(request),
                "probability": probability,
                "predicted": predicted,
                "threshold": threshold,
                "trained_at": model_trained_at,
                "warnings": json.dumps(warnings),
            },
        )


def load_loans() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "loans.csv", low_memory=False)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["HasCoSigner", "HasDependents", "HasMortgage"]:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map({"Yes": 1, "No": 0})
    return df


@lru_cache(maxsize=1)
def get_engine():
    required = [
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
    ]
    missing = [k for k in required if not os.getenv(k)]
    if missing:
        raise RuntimeError(f"Missing environment Variables {','.join(missing)}")
    url = (
        f"postgresql+psycopg://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}"
        f"@{os.getenv('POSTGRES_HOST')}:{os.getenv('POSTGRES_PORT')}/{os.getenv('POSTGRES_DB')}"
    )
    return create_engine(url)


def save_to_db(df: pd.DataFrame, table: str = "loans") -> None:
    df.to_sql(table, get_engine(), if_exists="replace", index=False, chunksize=10_000)


def read_from_db(query: str = "SELECT * FROM loans") -> pd.DataFrame:
    return pd.read_sql(query, get_engine())


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["LoanToIncome"] = d["LoanAmount"] / d["Income"]
    d["AnnualInterestCost"] = d["LoanAmount"] * d["InterestRate"] / 100 / d["Income"]
    return d
