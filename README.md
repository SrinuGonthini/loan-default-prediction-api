# Loan Default Prediction API

Predicts whether a loan applicant will default, using a machine learning model stored in Postgres and served through a FastAPI API in Docker.

## Status
Day 11: preprocessing pipeline and model comparison complete (logistic regression, random forest, gradient boosting). Next: cross-validation, hyperparameter tuning and saving the model.

## Tech stack
Python, uv, NumPy, pandas, matplotlib, seaborn, SQLAlchemy, scikit-learn, PostgreSQL, FastAPI, Docker

## Project plan
- [x] Exploratory data analysis
- [x] Load cleaned data into Postgres
- [x] Baseline models and evaluation metrics
- [x] Train and compare 3 models
- [ ] Cross-validation and tuning
- [ ] Serve the best model with FastAPI
- [ ] Dockerize and deploy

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
- **Class weights and a lower threshold trade precision for recall.** The balanced model catches 69.9% of defaults but flags 14,972 repaid loans. Lowering the threshold of the plain model to 0.20 gives F1 0.355: 2,556 defaults caught, 5,915 repaid loans flagged.
- **The threshold was chosen on the test set**, so the 0.20 result is slightly optimistic. It will be re-chosen with cross-validation.

![Confusion matrices](reports/figures/06_confusion_matrix.png)
![ROC curves](reports/figures/07_roc_curves.png)

### 2. Preprocessing pipeline and engineered features
A `ColumnTransformer` scales the numeric columns and one-hot encodes the 4 text columns. Two engineered features are added: loan-to-income (`LoanAmount / Income`) and annual interest cost (`LoanAmount x InterestRate / Income`). Both use only feature columns, never the target. All variants use balanced class weights.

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

- **Neither tree model beats logistic regression.** The ROC-AUC differences (0.004 to 0.007) are within the noise of a single test split, so the models are about equal.
- **The random forest overfits** (train 0.843 against test 0.755); gradient boosting overfits a little (0.791 against 0.758); logistic regression does not.
- **F1 at a fixed 0.5 cutoff is not a fair comparison.** The forest's higher F1 comes from flagging fewer loans, so ROC-AUC and PR-AUC are used to compare models.
- **Feature importance agrees with the logistic model:** by permutation importance, age (0.079), annual interest cost (0.045), months employed (0.029) and interest rate (0.019) matter most; loan amount and loan term add nothing.
- The simple logistic regression is the best candidate so far: equal ranking quality, no overfitting, fast and easy to explain.

![Model comparison ROC curves](reports/figures/09_model_comparison_roc.png)

## Project structure
```
data/        raw and cleaned CSV files (not committed)
notebooks/   01_eda.ipynb (exploration), 02_modeling.ipynb (models and metrics)
reports/     saved charts
src/         reusable code (loan_data.py: load, clean, save to and read from Postgres)
```

## How to run
Requires [uv](https://docs.astral.sh/uv/) and Docker.

1. Install dependencies:
   ```
   uv sync
   ```
2. Start Postgres (use your own password):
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
6. Open `notebooks/02_modeling.ipynb` and run all cells. It reads the data back from Postgres.

## Limitations
- The dataset appears synthetic: features are almost uncorrelated and credit score is nearly uninformative. Results show the pipeline, not real lending behaviour.
- Age, marital status and education are sensitive attributes. A real credit model would need fairness checks and legal review.
- Model comparisons use one train/test split and untuned settings, so small differences are within noise. Cross-validation and tuning come next.
- The 0.20 threshold in the baseline table was chosen on the test set and is slightly optimistic.
