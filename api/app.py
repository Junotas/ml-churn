import json
import math
import os
from datetime import timedelta
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_jwt_extended import (JWTManager, create_access_token, get_jwt_identity,
                                jwt_required)
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "model" / "churn_pipeline.joblib"
INFO_PATH = BASE_DIR / "model" / "model_info.json"

model = joblib.load(MODEL_PATH)
model_info = json.loads(INFO_PATH.read_text(encoding="utf-8"))

NUMERIC = model_info["numeric_features"]                  # tenure, MonthlyCharges, TotalCharges
CATEGORICAL = model_info["categorical_features"]          # {kolumn: [tillåtna värden]}
FEATURES = NUMERIC + list(CATEGORICAL)
THRESHOLD = model_info["threshold"]
NULLABLE = {"TotalCharges"}   # saknas för helt nya kunder – pipelinen imputerar 0
MAX_BATCH = 1000


app = Flask(__name__)
app.json.ensure_ascii = False
app.json.sort_keys = False
app.config["JWT_SECRET_KEY"] = os.environ.get("JWT_SECRET_KEY", "byt-ut-denna-hemlighet-i-produktion-1234")
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=1)
jwt = JWTManager(app)

USERS = {
    "ludvig": generate_password_hash("churn123"),
    "lärare": generate_password_hash("examen2026"),
}


@jwt.unauthorized_loader
def missing_token(reason):
    return jsonify(error="Token saknas. Logga in via POST /login och skicka "
                         "'Authorization: Bearer <token>'.", details=reason), 401


@jwt.invalid_token_loader
def invalid_token(reason):
    return jsonify(error="Ogiltig token.", details=reason), 401


@jwt.expired_token_loader
def expired_token(_header, _payload):
    return jsonify(error="Token har gått ut. Logga in igen via POST /login."), 401


@app.errorhandler(HTTPException)
def http_error(e):
    return jsonify(error=e.name, details=e.description), e.code


@app.errorhandler(Exception)
def server_error(e):
    app.logger.exception("Oväntat fel")
    return jsonify(error="Internt serverfel."), 500


# --------------------------------------------------------------------------- #
# Validering av indata
# --------------------------------------------------------------------------- #
def validate_customer(obj, prefix=""):
    """Returnerar (rad, fel). rad är en dict med modellens features."""
    if not isinstance(obj, dict):
        return None, [f"{prefix}varje kund måste vara ett JSON-objekt"]

    errors, row = [], {}
    for col in NUMERIC:
        if col not in obj:
            errors.append(f"{prefix}'{col}' saknas")
            continue
        val = obj[col]
        if val is None and col in NULLABLE:
            row[col] = float("nan")
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            errors.append(f"{prefix}'{col}' måste vara ett tal, fick {val!r}")
        elif val < 0:
            errors.append(f"{prefix}'{col}' får inte vara negativt, fick {val}")
        else:
            row[col] = float(val)

    for col, allowed in CATEGORICAL.items():
        if col not in obj:
            errors.append(f"{prefix}'{col}' saknas")
            continue
        val = obj[col]
        if isinstance(val, bool) or val not in allowed:
            errors.append(f"{prefix}'{col}' har ogiltigt värde {val!r}. Tillåtna värden: {allowed}")
        else:
            row[col] = val
    return row, errors


def risk_level(p):
    return "hög" if p >= 0.7 else "medel" if p >= THRESHOLD else "låg"


def format_result(p):
    p = float(p)
    churn = p >= THRESHOLD
    return {
        "churn": churn,
        "prediction": "Yes" if churn else "No",
        "churn_probability": round(p, 4),
        "stay_probability": round(1 - p, 4),
        "risk_level": risk_level(p),
    }


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return jsonify(
        name="Churn-API",
        description="Förutsäger om en telekomkund kommer att säga upp sitt abonnemang.",
        endpoints={
            "GET /health": "Hälsokontroll",
            "GET /model-info": "Information om modellen",
            "POST /login": "Logga in, returnerar JWT-token",
            "POST /predict": "Prediktion för en kund eller en lista med kunder (kräver token)",
        },
    )


@app.get("/health")
def health():
    return jsonify(status="ok", model_loaded=model is not None)


@app.get("/model-info")
def get_model_info():
    return jsonify(
        model_type=model_info["model_type"],
        target=model_info["target"],
        threshold=THRESHOLD,
        features={"numeric": NUMERIC, "categorical": CATEGORICAL},
        nullable_features=sorted(NULLABLE),
        test_metrics=model_info["test_metrics"],
        baseline_test_metrics=model_info["baseline_test_metrics"],
        train_size=model_info["train_size"],
        test_size=model_info["test_size"],
        sklearn_version=model_info["sklearn_version"],
    )


@app.post("/login")
def login():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Body måste vara JSON med 'username' och 'password'."), 400
    username, password = data.get("username"), data.get("password")
    if not isinstance(username, str) or not isinstance(password, str):
        return jsonify(error="'username' och 'password' måste anges som text."), 400
    if username not in USERS or not check_password_hash(USERS[username], password):
        return jsonify(error="Fel användarnamn eller lösenord."), 401
    token = create_access_token(identity=username)
    return jsonify(access_token=token, token_type="Bearer", expires_in=3600)


@app.post("/predict")
@jwt_required()
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify(error="Body måste vara giltig JSON (Content-Type: application/json)."), 400

    # Tre format: ett kundobjekt, en lista med kunder, eller {"customers": [...]}
    single = isinstance(data, dict) and "customers" not in data
    customers = [data] if single else (data["customers"] if isinstance(data, dict) else data)

    if not isinstance(customers, list) or not customers:
        return jsonify(error="Skicka ett kundobjekt, en lista med kunder eller {'customers': [...]}."), 400
    if len(customers) > MAX_BATCH:
        return jsonify(error=f"Max {MAX_BATCH} kunder per anrop."), 400

    rows, errors = [], []
    for i, obj in enumerate(customers):
        row, errs = validate_customer(obj, prefix="" if single else f"kund {i}: ")
        rows.append(row)
        errors.extend(errs)
    if errors:
        return jsonify(error="Ogiltig indata.", details=errors), 400

    X = pd.DataFrame(rows, columns=FEATURES)
    probabilities = model.predict_proba(X)[:, 1]
    results = [format_result(p) for p in probabilities]

    if single:
        return jsonify(**results[0], requested_by=get_jwt_identity())
    return jsonify(count=len(results), predictions=results, requested_by=get_jwt_identity())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
