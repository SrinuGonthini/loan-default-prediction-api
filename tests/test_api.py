import pytest
from fastapi.testclient import TestClient

from api import app

VALID = {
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


@pytest.fixture(scope="module")
def client():
    mp = pytest.MonkeyPatch()
    mp.setattr("api.init_prediction_table", lambda: None)
    mp.setattr("api.log_prediction", lambda *a, **k: None)
    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    body = client.get("/model-info").json()
    assert 0 < body["threshold"] < 1
    assert len(body["features"]) == 16


def test_predict_valid(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["warnings"] == []
    assert set(body["drivers"]) == {"towards_default", "towards_repaid"}


def test_risker_applicant_scores_higher(client):
    high = {**VALID, "Age": 22, "InterestRate": 24.0, "EmploymentType": "Unemployed"}
    low = {
        **VALID,
        "Age": 60,
        "InterestRate": 4.0,
        "EmploymentType": "Full-time",
        "MonthsEmployed": 100,
    }
    p_high = client.post("/predict", json=high).json()["default_probability"]
    p_low = client.post("/predict", json=low).json()["default_probability"]
    assert p_high > p_low


@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("Age", 10),
        ("Income", 0),
        ("EmploymentType", "Fulltime"),
        ("HasMortgage", 2),
    ],
)
def test_invalid_input_returns_422(client, field, bad_value):
    response = client.post("/predict", json={**VALID, field: bad_value})
    assert response.status_code == 422


def test_missing_fields_return_422(client):
    payload = {k: v for k, v in VALID.items() if k != "Income"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "Income" in response.text


def test_out_of_range_input_gives_warnings_but_still_predicts(client):
    response = client.post("/predict", json={**VALID, "Age": 85})
    assert response.status_code == 200
    assert any("Age" in w for w in response.json()["warnings"])


def test_predict_without_model_returns_503(monkeypatch):
    monkeypatch.setattr("api.state", {})
    response = TestClient(app).post("/predict", json=VALID)
    assert response.status_code == 503


def test_prediction_still_works_if_storing_fails(client, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("database dowm")

    monkeypatch.setattr("api.log_prediction", boom)
    assert client.post("/predict", json=VALID).status_code == 200
