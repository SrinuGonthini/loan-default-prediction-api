import json
import logging
import sklearn
from contextlib import asynccontextmanager
from typing import Literal
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from loan_data import ROOT, init_prediction_table, log_prediction

MODEL_DIR = ROOT / "models"
state: dict = {}

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger("loan_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        model = joblib.load(MODEL_DIR / "model.joblib")
        meta = json.loads((MODEL_DIR / "metadata.json").read_text())
        state["model"], state["meta"] = model, meta
        if meta.get("sklearn_version") != sklearn.__version__:
            logger.warning(
                "Model train with scikit_learn %s but %s is installed",
                meta.get("sklearn_version"),
                sklearn.__version__,
            )
    except FileNotFoundError:
        print("WARNING: model files not found. Run 'uv run python src/train.py' first.")
    try:
        init_prediction_table()
        state["db_ok"] = True
    except Exception:
        logger.exception("Could not reach postgre; predictions will not be stored")
        state["db_ok"] = False
    yield
    state.clear()


app = FastAPI(title="Loan-Default-Prediction-API", version="0.2.0", lifespan=lifespan)


class LoanApplication(BaseModel):
    Age: int = Field(ge=18, le=100)
    Income: float = Field(gt=0)
    LoanAmount: float = Field(gt=0)
    CreditScore: int = Field(ge=300, le=850)
    MonthsEmployed: int = Field(ge=0)
    NumCreditLines: int = Field(ge=0)
    InterestRate: float = Field(ge=0, le=100)
    LoanTerm: int = Field(gt=0)
    DTIRatio: float = Field(ge=0, le=1)
    HasMortgage: Literal[0, 1]
    HasDependents: Literal[0, 1]
    HasCoSigner: Literal[0, 1]
    EmploymentType: Literal["Full-time", "Part-time", "Self-employed", "Unemployed"]
    Education: Literal["High School", "Bachelor's", "Master's", "PhD"]
    LoanPurpose: Literal["Home", "Auto", "Education", "Business", "Other"]
    MaritalStatus: Literal["Single", "Married", "Divorced"]

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "Age": 30,
                    "Income": 50000,
                    "LoanAmount": 120000,
                    "CreditScore": 600,
                    "MonthsEmployed": 12,
                    "NumCreditLines": 3,
                    "InterestRate": 18.0,
                    "LoanTerm": 36,
                    "DTIRatio": 0.5,
                    "HasMortgage": 0,
                    "HasDependents": 0,
                    "HasCoSigner": 0,
                    "EmploymentType": "Unemployed",
                    "Education": "High School",
                    "LoanPurpose": "Business",
                    "MaritalStatus": "Single",
                }
            ]
        }
    }


class Prediction(BaseModel):
    default_probability: float
    default_predicted: bool
    threshold: float
    trained_at: str
    warnings: list[str] = []
    drivers: dict[str, list[dict]]


def get_loaded():
    if "model" not in state or "meta" not in state:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run 'uv run python src/train.py', then restart the API.",
        )
    return state["model"], state["meta"]


def range_warnings(values: dict, ranges: dict) -> list[str]:
    out = []
    for col, (lo, hi) in ranges.items():
        v = values[col]
        if v < lo or v > hi:
            out.append(
                f"Age {v:g} is outside the training range ({lo:g} to {hi:g}); the prediction may be less reliable"
            )
    return out


def top_drivers(model, row: pd.DataFrame, n: int = 3) -> dict:
    ct = model.named_steps["columntransformer"]
    lr = model.named_steps["logisticregression"]
    X = model[:-1].transform(row)
    if hasattr(X, "toarray"):
        X = X.toarray()
    names = [
        s.replace("num__", "").replace("cat__", "") for s in ct.get_feature_names_out()
    ]
    contrib = X[0] * lr.coef_[0]
    order = np.argsort(contrib)
    up = [
        {"feature": names[i], "effect": round(float(contrib[i]), 3)}
        for i in order[::-1][:n]
        if contrib[i] > 0
    ]
    down = [
        {"feature": names[i], "effect": round(float(contrib[i]), 3)}
        for i in order[:n]
        if contrib[i] < 0
    ]
    return {"towards_default": up, "towards_repaid": down}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["meta"]


@app.post("/predict", response_model=Prediction)
def predict(application: LoanApplication):
    model, meta = get_loaded()
    values = application.model_dump()
    row = pd.DataFrame([values])[meta["features"]]
    proba = float(state["model"].predict_proba(row)[0, 1])
    predicted = bool(proba >= meta["threshold"])
    warns = range_warnings(values, meta.get("feature_ranges", {}))
    logger.info("predict_probability=%.4f predicted=%s warnings=%d", proba, predicted, len(warns)),
    if state.get("db_ok"):
        try:
            log_prediction(values, round(proba, 4), predicted, meta["threshold"], meta["trained_at"], warns)
        except Exception:
            logger.exception("Could not store Prediction")
    return Prediction(
        default_probability=round(proba, 4),
        default_predicted=predicted,
        threshold=meta["threshold"],
        trained_at=meta["trained_at"],
        warnings=warns,
        drivers=top_drivers(model, row),
    )
