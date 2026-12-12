# Loan Default Prediction API

Predicts whether a loan applicant will default, using a machine learning model trained on data stored in Postgres and served through a FastAPI API that explains each prediction. The service runs in Docker, alone or together with Postgres through docker-compose.

## Status
Complete (v2.0). The model, tested API and Docker setup are finished; see the Live demo section for the running service and the demo video.

## At a glance
| | |
|---|---|
| Data | 255,347 loans, 16 features, 11.6% defaults |
| Key finding | A model with 88.4% accuracy caught only 2.4% of defaults, so models are judged on precision, recall, F1, ROC-AUC and PR-AUC |
| Chosen model | Logistic regression on 18 features (tied with gradient boosting, simpler, no overfitting) |
| Test result (threshold 0.175, chosen by cross-validation) | ROC-AUC 0.762, recall 0.519, precision 0.296, F1 0.377 |
| Service | FastAPI with input validation, out-of-range warnings, per-prediction explanations, tests, Docker |

## Live demo
| | Link |
|---|---|
| Live API docs (Swagger) | [https://loan-default-prediction-api-p0kg.onrender.com/docs](https://loan-default-prediction-api-p0kg.onrender.com/docs) |
| Live Demo Video | [https://drive.google.com/file/d/1312PHMQK3aYNvotzufPQk2CxSn24lL0q/view?usp=sharing](https://drive.google.com/file/d/1312PHMQK3aYNvotzufPQk2CxSn24lL0q/view?usp=sharing) |

On a free hosting tier the service may sleep after a period without traffic, so the first request can take about a minute.

![API endpoints](reports/screenshots/01_docs_endpoints.png)
![Prediction with explanation](reports/screenshots/02_predict_response.png)

## Architecture
```mermaid
flowchart TD
    CSV[(loans.csv)] -->|load| PG[(Postgres: loans)]
    PG -->|read| TR[train.py: cross-validation and threshold]
    TR --> M[model.joblib and metadata.json]
    M --> API[FastAPI: /health /model-info /predict]
    C[Client] -->|JSON| API
    API -->|probability, decision, drivers| C
    API -.->|optional log| PRED[(Postgres: predictions)]
    subgraph Docker Compose
        API
        PRED
    end
```

## Tech stack
Python, uv, NumPy, pandas, matplotlib, seaborn, SQLAlchemy, scikit-learn, joblib, PostgreSQL, FastAPI, Pydantic, pytest, Docker, Docker Compose

## Project plan
- [x] Exploratory data analysis
- [x] Load cleaned data into Postgres
- [x] Baseline models and evaluation metrics
- [x] Train and compare 3 models
- [x] Cross-validation and tuning
- [x] Reproducible training script and saved model
- [x] FastAPI service (`/health`, `/model-info`, `/predict`)
- [x] Input hardening, prediction explanations and automated tests
- [x] Logging and prediction storage in Postgres
- [x] Verify API predictions against the notebook
- [x] Dockerize (Dockerfile, docker-compose)
- [ ] Deploy and add demo video link

## Dataset
255,347 loans with 16 features, the target `Default` (1 = defaulted, 0 = repaid) and a loan ID. There are no missing values and no duplicate rows.

Source: [Loan Default dataset on Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default). Download the CSV and save it as `data/loans.csv` (the `data/` folder is not committed to Git).

## Findings from EDA
Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

- **The data is imbalanced.** 11.6% of loans default (29,653 of 255,347), about 7.6 repaid loans for every default. Models are judged on precision, recall, F1 and ROC-AUC, not accuracy.
- **Defaulted loans differ from repaid loans:**

| Feature (average) | Defaulted | Repaid |
|---|---|---|
| Age | 36.6 | 44.4 |
| Income | 71,845 | 83,899 |
| Loan amount | 144,515 | 125,354 |
| Credit score | 559 | 576 |
| Interest rate (%) | 15.9 | 13.2 |

- **Employment matters most among categories:** unemployed borrowers default at 13.6%, full-time workers at 9.5%. Education, marital status and loan purpose differ by only 2 to 3 percentage points.
- **Age is the strongest signal:** the default rate falls from 20.8% (ages 18-25) to 5.5% (ages 56-69).
- **Strongest correlations with default:** age (-0.17), interest rate (+0.13), income (-0.10), months employed (-0.10), loan amount (+0.09). Credit score is weak (-0.03).
- **Features are almost uncorrelated with each other**, so none is redundant.

![Class balance](reports/figures/01_class_balance.png)
![Default rate by age group](reports/figures/04_default_by_age.png)
![Correlation heatmap](reports/figures/05_Correlation.png)

## Results
Full analysis: [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb)

All models use a stratified 80/20 train/test split (204,277 training rows, 51,070 test rows, 11.6% defaults in both). Scaling and encoding sit inside scikit-learn pipelines, so they learn from the training data only.

### 1. Baselines (12 numeric columns)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (always "no default") | 0.884 | 0.000 | 0.000 | 0.000 | 0.500 | 0.116 |
| Logistic regression | 0.885 | 0.569 | 0.024 | 0.045 | 0.747 | 0.300 |
| Logistic regression, balanced class weights | 0.672 | 0.217 | 0.699 | 0.331 | 0.747 | 0.299 |
| Logistic regression, threshold 0.20 | 0.818 | 0.302 | 0.431 | 0.355 | 0.747 | 0.300 |

- **Accuracy is misleading here.** The dummy scores 88.4% by never predicting a default, and plain logistic regression catches only 140 of 5,931 defaults.
- **Class weights and a lower threshold trade precision for recall.** The balanced model catches 69.9% of defaults but flags 14,972 repaid loans. Lowering the threshold of the plain model to 0.20 gives F1 0.355.
- **The 0.20 threshold was chosen on the test set**, so that row is slightly optimistic. The threshold is re-chosen with cross-validation in section 4.

![Confusion matrices](reports/figures/06_confusion_matrix.png)
![ROC curves](reports/figures/07_roc_curves.png)

### 2. Preprocessing pipeline and engineered features
A `ColumnTransformer` scales the numeric columns and one-hot encodes the 4 text columns. Two engineered features are added: loan-to-income (`LoanAmount / Income`) and annual interest cost (`LoanAmount x InterestRate / Income`). Both use only feature columns, never the target. All variants in this table use balanced class weights.

| Model (balanced weights) | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Numeric only (12 features) | 0.747 | 0.299 | 0.217 | 0.699 | 0.331 |
| + categorical columns (16 features) | 0.753 | 0.311 | 0.220 | 0.699 | 0.334 |
| + engineered features (18 features) | 0.762 | 0.336 | 0.228 | 0.697 | 0.344 |

The gains are small but consistent: ROC-AUC rises from 0.747 to 0.762 and PR-AUC from 0.299 to 0.336.

**What the logistic model uses** (odds ratio per one standard deviation, or for switching a category on):
- Towards default: loan-to-income (1.63), interest rate (1.61), unemployed (1.16).
- Towards repaid: age (0.55), months employed (0.71), full-time employment (0.75), home loans (0.82).
- Every direction matches the EDA.

![Logistic regression coefficients](reports/figures/08_coefficients.png)

### 3. Tree models

| Model (balanced weights, 18 features) | ROC-AUC | PR-AUC | Precision | Recall | F1 | Train ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic regression | 0.762 | 0.336 | 0.228 | 0.697 | 0.344 | 0.756 |
| Random forest | 0.755 | 0.324 | 0.258 | 0.596 | 0.360 | 0.843 |
| Gradient boosting | 0.758 | 0.331 | 0.231 | 0.671 | 0.343 | 0.791 |

- **Neither tree model beats logistic regression.** The random forest overfits (train 0.843 against test 0.755); gradient boosting overfits a little; logistic regression does not.
- **F1 at a fixed 0.5 cutoff is not a fair comparison.** The forest's higher F1 comes from flagging fewer loans, so ROC-AUC and PR-AUC are used to compare models.
- **Feature importance agrees with the logistic model:** by permutation importance, age (0.079), annual interest cost (0.045), months employed (0.029) and interest rate (0.019) matter most; loan amount and loan term add nothing.

![Model comparison ROC curves](reports/figures/09_model_comparison_roc.png)

### 4. Cross-validation, tuning and the decision threshold
Five-fold stratified cross-validation on the training data (the test set is not used for any choice in this section):

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Logistic regression | 0.756 ± 0.003 | 0.326 ± 0.004 |
| Gradient boosting | 0.752 ± 0.003 | 0.320 ± 0.004 |
| Random forest | 0.748 ± 0.004 | 0.313 ± 0.004 |

- **The ranking matches the test set.** Logistic regression and gradient boosting are effectively tied, and the random forest is clearly last.
- **Tuning did not help.** Every regularization strength gave the same logistic ROC-AUC (0.7558), and the best of 12 random gradient boosting settings scored 0.752, the same as the untuned model.
- **The chosen model is plain logistic regression on 18 features**: tied for best, simple, fast, and its probabilities reflect real risk.

**Decision threshold.** Out-of-fold predictions on the training data pick the threshold with the best F1: **0.175** (F1 is 0.360 at 0.150, 0.367 at 0.175, 0.364 at 0.200, so the peak is flat). Test set result, used once:

| Final model: logistic regression, threshold 0.175 | Value |
|---|---|
| ROC-AUC | 0.762 |
| PR-AUC | 0.337 |
| Precision | 0.296 |
| Recall | 0.519 |
| F1 | 0.377 |
| Accuracy | 0.801 |

| | Predicted repaid | Predicted default |
|---|---|---|
| **Actually repaid** | 37,805 | 7,334 |
| **Actually defaulted** | 2,851 | 3,080 |

- The model flags 10,414 loans (20.4%) and catches 51.9% of all defaults. About 30% of flagged loans really default, roughly 2.5 times the 11.6% base rate, and 16.2% of repaid loans are flagged by mistake.
- **0.175 maximises F1**, which treats a missed default and a false alarm as equally costly. A real lender would choose the threshold from the actual cost of each.

## Model training and API

### Reproducible training
`src/train.py` rebuilds the final model from Postgres with one command and saves the whole pipeline (feature engineering, scaling, encoding and logistic regression) to `models/model.joblib`, plus `models/metadata.json` (training date, scikit-learn version, threshold, expected features, training ranges and metrics). Its output reproduces the notebook:

| Metric | Value |
|---|---|
| Cross-validated ROC-AUC (training data) | 0.756 |
| Test ROC-AUC | 0.762 |
| Test PR-AUC | 0.337 |
| Test precision / recall / F1 (threshold 0.175) | 0.296 / 0.519 / 0.377 |

The cross-validated score (0.756) is the realistic expectation for new loans; the test set came out slightly easier.

### API
| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status, whether the model is loaded and whether Postgres is connected |
| `GET /model-info` | Contents of `metadata.json` (threshold, features, metrics, training date) |
| `POST /predict` | Default probability, decision and explanation for one loan application |

The API's probability for a test row matches the notebook's (0.0301 for the first test row), so the service applies the same preprocessing and model.

**Input validation.** `/predict` takes the 16 raw fields. Numeric fields have range checks (for example age 18 to 100, income above 0) and categorical fields accept only the values seen in training. Invalid requests return `422` naming the field and never reach the model.

**Response fields of `/predict`:**

| Field | Meaning |
|---|---|
| `default_probability` | Predicted probability of default |
| `default_predicted` | `true` when the probability is at or above the threshold (0.175) |
| `threshold` | The threshold used |
| `trained_at` | When the loaded model was trained |
| `warnings` | One message for each numeric input outside the training range; the model still answers, but the result may be less reliable |
| `drivers` | The top factors pushing this applicant towards default and towards repaid |

**Explanations (`drivers`).** For logistic regression, each feature's contribution is its weight multiplied by the applicant's (scaled) value, so the contributions plus the intercept reproduce the model's score exactly. Numeric effects are relative to the average applicant; for categories the effect is the selected category's weight. The drivers describe the model, not cause and effect.

**Errors.** If the model files are missing, the service still starts, `/health` reports `model_loaded: false`, and `/predict` returns `503` with instructions.

**Logging and storage.** The API logs each prediction and stores the request and result in a `predictions` table in Postgres (created automatically). Storing is optional: if Postgres is unreachable or not configured, predictions are still returned and the reason is logged. The connection is checked at startup, so restart the API after bringing the database up.

Interactive documentation is generated at `/docs`.

### Tests
```
uv run pytest -v
```
The tests cover feature engineering, the range warnings, `/health`, `/model-info`, valid predictions (including a sanity check that a riskier applicant scores higher), invalid and missing inputs (`422`), out-of-range inputs (warning, still answers), clean driver names, a missing model (`503`), and that a failure to store a prediction does not break the response. The tests never write to the real database. Train the model first (or use the committed model files), because the API tests load `models/model.joblib`.

## Docker
The API is packaged as a container image, and docker-compose starts it together with Postgres.

**Image (`Dockerfile`).** Based on a slim Python image. Dependencies are installed from `uv.lock` (exact versions, no dev tools) in their own layer, so editing the code does not reinstall libraries. The trained model files are copied into the image, the API runs as a non-root user, and it listens on `$PORT` (default 8000). `.dockerignore` keeps `.env`, data, notebooks and tests out of the image.

**Option 1: the API alone** (works without a database; predictions are returned but not stored):
```
docker build -t loan-api .
docker run --rm -p 8000:8000 loan-api
```

**Option 2: API and Postgres with docker-compose:**
```
docker compose up --build -d     # start both services
docker compose ps                # both should become healthy
docker compose logs -f api       # follow the API logs
docker compose down              # stop (the data is kept in the volume)
```
- Inside the compose network the API reaches the database at the host name `db`, so no `localhost` settings are needed.
- Database settings come from your `.env` file; the password is never written into `compose.yaml`.
- The Postgres data lives in the `loan-data` Docker volume, so the `loans` and `predictions` tables survive `docker compose down`. Create the volume once with `docker volume create loan-data` if it does not exist, and stop any separate `loan-db` container first.
- The API starts only after Postgres is healthy. Open http://127.0.0.1:8000/docs.

The model files in `models/` are committed so the image and any deployment contain the model. After retraining with `train.py`, rebuild the image.

## Project structure
```
data/            raw and cleaned CSV files (not committed)
models/          model.joblib and metadata.json (committed so the Docker image includes the model)
notebooks/       01_eda.ipynb (exploration), 02_modeling.ipynb (models, tuning, metrics, saved-model check)
reports/         saved charts (figures/) and demo screenshots (screenshots/)
src/             loan_data.py (load, clean, features, Postgres), train.py (training), api.py (FastAPI service)
tests/           test_units.py, test_api.py
Dockerfile       container image for the API
compose.yaml     API and Postgres services
.dockerignore    files kept out of the image
```

## How to run locally
Requires [uv](https://docs.astral.sh/uv/) and Docker.

1. Install dependencies:
   ```
   uv sync
   ```
2. Start Postgres (use your own password), or use docker-compose as described above:
   ```
   docker run --name loan-db -e POSTGRES_PASSWORD=your_password -e POSTGRES_DB=loans -p 5432:5432 -v loan-data:/var/lib/postgresql/data -d postgres:16
   ```
   If port 5432 is already in use, map another one (for example `-p 5433:5432`) and use the same port below.
3. Create a `.env` file in the repo root with matching values:
   ```
   POSTGRES_USER=postgres
   POSTGRES_PASSWORD=your_password
   POSTGRES_DB=loans
   POSTGRES_HOST=localhost
   POSTGRES_PORT=5432
   ```
4. Put the dataset at `data/loans.csv`, then check that it loads:
   ```
   uv run python src/loan_data.py
   ```
5. Open `notebooks/01_eda.ipynb` and run all cells. This also loads the data into the `loans` table in Postgres.
6. Optional, because the trained model is committed: retrain and save the model (reads from Postgres, or use `--csv` to read the CSV instead):
   ```
   uv run python src/train.py
   ```
7. Start the API and open http://127.0.0.1:8000/docs:
   ```
   uv run uvicorn api:app --app-dir src
   ```
8. Run the tests:
   ```
   uv run pytest -v
   ```
9. Optional: open `notebooks/02_modeling.ipynb` and run all cells to reproduce the model comparison. The cross-validation and tuning cells take several minutes.

Example request:
```
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"Age":30,"Income":50000,"LoanAmount":120000,"CreditScore":600,"MonthsEmployed":12,"NumCreditLines":3,"InterestRate":18.0,"LoanTerm":36,"DTIRatio":0.5,"HasMortgage":0,"HasDependents":0,"HasCoSigner":0,"EmploymentType":"Unemployed","Education":"High School","LoanPurpose":"Business","MaritalStatus":"Single"}'
```

## Limitations
- The dataset appears synthetic: features are almost uncorrelated and credit score is nearly uninformative. Results show the pipeline, not real lending behaviour.
- Age, marital status and education are sensitive attributes, and age is the model's strongest feature, so it often appears as a driver. A real credit model would need fairness checks and legal review, and age could not be given as a reason for a decision.
- The test set was also used to compare models before cross-validation was added, so it is not perfectly untouched. The cross-validated scores are the more reliable estimate.
- The threshold maximises F1; a real lender would set it from the cost of a missed default against a false alarm.
- The drivers explain a linear model. Overlapping features (for example loan-to-income and annual interest cost) share credit between them, and values outside the training range are extrapolated (with a warning).
- Stored requests are personal data in a real system and would need consent, a retention period and access control. The API has no authentication yet.
- The model is committed to the repository because it is tiny; larger models would need artifact storage.
- Probability calibration has not been checked.
