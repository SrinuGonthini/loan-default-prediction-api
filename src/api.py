import json
from contextlib import asynccontextmanager
from typing import Literal
import pandas as pd
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field
from loan_data import ROOT

MODEL_DIR = ROOT / "models"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = joblib.load(MODEL_DIR / "model.joblib")
    state["meta"] = json.loads((MODEL_DIR / "metadata.json").read_text())
    yield
    state.clear()


app = FastAPI(title="Loan-Default-Prediction-API", version="0.1.0", lifespan=lifespan)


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


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    return state["meta"]


@app.post("/predict", response_model=Prediction)
def predict(application: LoanApplication):
    meta = state["meta"]
    row = pd.DataFrame([application.model_dump()])[meta["features"]]
    proba = float(state["model"].predict_proba(row)[0, 1])
    return Prediction(
        default_probability=round(proba, 4),
        default_predicted=proba >= meta["threshold"],
        threshold=meta["threshold"],
    )
