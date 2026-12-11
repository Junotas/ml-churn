"""Tester för API:t. Kör från projektets rotmapp med:  python -m pytest -q"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))
from app import app  # noqa: E402

CUSTOMER = {
    "tenure": 2, "MonthlyCharges": 70.7, "TotalCharges": 151.65, "SeniorCitizen": 0,
    "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}
LOYAL = {**CUSTOMER, "tenure": 70, "TotalCharges": 4900.0, "InternetService": "DSL",
         "Contract": "Two year", "PaymentMethod": "Credit card (automatic)", "TechSupport": "Yes"}


@pytest.fixture
def client():
    return app.test_client()


@pytest.fixture
def auth(client):
    token = client.post("/login", json={"username": "ludvig", "password": "churn123"}).json["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json["status"] == "ok"


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    assert "Contract" in r.json["features"]["categorical"]
    assert "recall" in r.json["test_metrics"]


def test_login_wrong_password(client):
    r = client.post("/login", json={"username": "ludvig", "password": "fel"})
    assert r.status_code == 401


def test_predict_requires_token(client):
    assert client.post("/predict", json=CUSTOMER).status_code == 401


def test_predict_single(client, auth):
    r = client.post("/predict", json=CUSTOMER, headers=auth)
    assert r.status_code == 200
    assert r.json["churn"] is True
    assert 0 <= r.json["churn_probability"] <= 1


def test_predict_batch(client, auth):
    r = client.post("/predict", json={"customers": [CUSTOMER, LOYAL]}, headers=auth)
    assert r.status_code == 200 and r.json["count"] == 2
    assert r.json["predictions"][0]["churn_probability"] > r.json["predictions"][1]["churn_probability"]


def test_predict_null_total_charges(client, auth):
    r = client.post("/predict", json={**CUSTOMER, "tenure": 0, "TotalCharges": None}, headers=auth)
    assert r.status_code == 200


def test_missing_field(client, auth):
    bad = {k: v for k, v in CUSTOMER.items() if k != "tenure"}
    r = client.post("/predict", json=bad, headers=auth)
    assert r.status_code == 400 and any("tenure" in d for d in r.json["details"])


def test_wrong_type(client, auth):
    r = client.post("/predict", json={**CUSTOMER, "MonthlyCharges": "mycket"}, headers=auth)
    assert r.status_code == 400


def test_invalid_category(client, auth):
    r = client.post("/predict", json={**CUSTOMER, "Contract": "Tio år"}, headers=auth)
    assert r.status_code == 400


def test_not_json(client, auth):
    r = client.post("/predict", data="inte json", headers=auth)
    assert r.status_code == 400
