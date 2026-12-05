import argparse
import json
import numpy as np
import sklearn

import joblib
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    recall_score,
    precision_score,
    f1_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from loan_data import read_from_db, clean, ROOT, add_features, load_loans

SEED = 42
MODEL_DIR = ROOT / "models"

RAW_NUMERIC = [
    "Age",
    "Income",
    "LoanAmount",
    "CreditScore",
    "MonthsEmployed",
    "NumCreditLines",
    "InterestRate",
    "LoanTerm",
    "DTIRatio",
    "HasMortgage",
    "HasDependents",
    "HasCoSigner",
]
CATEGORICAL = ["EmploymentType", "Education", "LoanPurpose", "MaritalStatus"]
ENGINEERED = ["LoanToIncome", "AnnualInterestCost"]
RAW_FEATURES = RAW_NUMERIC + CATEGORICAL


def build_pipeline():
    pre = ColumnTransformer(
        [
            ("nums", StandardScaler(), RAW_NUMERIC + ENGINEERED),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return make_pipeline(
        FunctionTransformer(add_features), pre, LogisticRegression(max_iter=1000)
    )


def main(use_csv: bool = False) -> None:
    df = clean(load_loans()) if use_csv else read_from_db()
    X, y = df[RAW_FEATURES], df["Default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(
        f"train {X_train.shape}, test {X_test.shape}, default rate {y_train.mean():.3f}"
    )

    pipe = build_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thresholds = np.arange(0.05, 0.505, 0.025)
    f1s = [
        f1_score(y_train, (oof >= t).astype(int), zero_division=0) for t in thresholds
    ]
    best_t = round(float(thresholds[int(np.argmax(f1s))]), 3)

    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= best_t).astype(int)

    metrics = {
        "cv_roc_auc": round(roc_auc_score(y_train, oof), 3),
        "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
        "test_pr_auc": round(average_precision_score(y_test, proba), 3),
        "test_recall": round(recall_score(y_test, pred), 3),
        "test_precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "test_f1": round(f1_score(y_test, pred, zero_division=0), 3),
    }
    print(json.dumps(metrics, indent=2))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "model.joblib")

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "threshold": best_t,
        "features": RAW_FEATURES,
        "feature_ranges": {
            c: [float(X_train[c].min()), float(X_train[c].max())] for c in RAW_NUMERIC
        },
        "n_train": int(len(X_train)),
        "metrics": metrics,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"saved{MODEL_DIR / 'model.joblib'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", action="store_true", help="read data/loans.csv instead of postgres"
    )
    main(use_csv=parser.parse_args().csv)
