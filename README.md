# Churn-API – förutsäg vilka telekomkunder som lämnar

Examinationsprojekt i Python och ML. Projektet går från data till webb-API:
EDA, förbehandling och träning av modellen görs i en notebook, och den tränade modellen görs sedan tillgänglig via ett Flask-API med JWT-inloggning.

**Frågeställning:** Kan vi förutsäga om en kund kommer att säga upp sitt abonnemang utifrån kundens tjänster, avtal och betalningsuppgifter?

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM/Kaggle), 7 043 kunder.

**Modell:** logistisk regression (`class_weight="balanced"`) i en scikit-learn `Pipeline` med imputering, skalning och one-hot-kodning.

**Resultat på testsetet:** recall 0,78 · precision 0,50 · F1 0,61 · ROC-AUC 0,84. Baseline (Dummy) har recall 0 och ROC-AUC 0,50.

## Projektstruktur

```
churn_projekt/
├── churn_projekt.ipynb        # Fas 1–3 + VG (modelljämförelse, PCA, KMeans)
├── data/
│   └── Telco-Customer-Churn.csv
├── model/
│   ├── churn_pipeline.joblib  # tränad pipeline (förbehandling + modell)
│   └── model_info.json        # features, tillåtna värden och testresultat
├── api/
│   ├── app.py                 # Flask-API
│   └── example_request.py     # exempelanrop med requests
├── tests/
│   └── test_api.py            # pytest-tester för API:t
├── requirements.txt
└── README.md
```

## Installation

Kräver Python 3.11 eller senare (testat med 3.13).

```bash
cd churn_projekt
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

`requirements.txt` låser `scikit-learn==1.9.1`. Det är samma version som modellen sparades med, vilket krävs för att `churn_pipeline.joblib` ska kunna laddas korrekt.

## Notebooken

Öppna `churn_projekt.ipynb` i VS Code eller Jupyter och kör **Restart & Run All**.
Notebooken läser `data/` och skriver om `model/churn_pipeline.joblib` och `model/model_info.json`.
Alla slumpsteg använder `random_state=42`, så resultatet blir detsamma varje gång.

## Starta API:t

Kör från projektets rotmapp:

```bash
python api/app.py
```

Servern startar på `http://127.0.0.1:5000`. Modellen laddas en gång när servern startar.
Valfritt: sätt miljövariabeln `JWT_SECRET_KEY` till en egen hemlighet, och `PORT` för att välja en annan port.

## Endpoints

| Metod | Endpoint | Token krävs | Beskrivning |
|---|---|---|---|
| GET | `/` | Nej | Översikt över API:t |
| GET | `/health` | Nej | Hälsokontroll: `{"status": "ok", "model_loaded": true}` |
| GET | `/model-info` | Nej | Modelltyp, features, tillåtna värden, tröskel och testresultat |
| POST | `/login` | Nej | Logga in med användarnamn och lösenord. Returnerar en JWT-token som gäller i 1 timme |
| POST | `/predict` | **Ja** | Prediktion för en kund eller för flera kunder i samma anrop |

### Användare (hårdkodade)

| Användarnamn | Lösenord |
|---|---|
| `ludvig` | `churn123` |
| `larare` | `examen2026` |

### Indata till `/predict`

Skicka rådata med samma kolumner som i datasetet. Ingen förbehandling behövs, eftersom pipelinen sköter den.
Alla 18 fält krävs:

| Fält | Typ | Tillåtna värden |
|---|---|---|
| `tenure` | tal ≥ 0 | antal månader som kund |
| `MonthlyCharges` | tal ≥ 0 | USD |
| `TotalCharges` | tal ≥ 0 eller `null` | USD (`null` för nya kunder, ersätts med 0) |
| `SeniorCitizen` | heltal | `0`, `1` |
| `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling` | text | `"Yes"`, `"No"` |
| `MultipleLines` | text | `"Yes"`, `"No"`, `"No phone service"` |
| `InternetService` | text | `"DSL"`, `"Fiber optic"`, `"No"` |
| `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | text | `"Yes"`, `"No"`, `"No internet service"` |
| `Contract` | text | `"Month-to-month"`, `"One year"`, `"Two year"` |
| `PaymentMethod` | text | `"Electronic check"`, `"Mailed check"`, `"Bank transfer (automatic)"`, `"Credit card (automatic)"` |

Extra fält, t.ex. `customerID` eller `gender`, ignoreras.

`/predict` tar emot tre format:
- **en kund:** ett JSON-objekt
- **flera kunder:** `{"customers": [ {...}, {...} ]}`
- **flera kunder:** en JSON-lista `[ {...}, {...} ]`

Max 1 000 kunder per anrop.

## Exempelanrop (curl)

**1. Logga in:**

```bash
curl -X POST http://127.0.0.1:5000/login \
  -H "Content-Type: application/json" \
  -d '{"username": "ludvig", "password": "churn123"}'
```

```json
{"access_token": "eyJhbGciOiJIUzI1NiIs...", "token_type": "Bearer", "expires_in": 3600}
```

**2. Prediktion för en kund** (byt `<TOKEN>` mot din token):

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <TOKEN>" \
  -d '{"tenure": 2, "MonthlyCharges": 70.7, "TotalCharges": 151.65, "SeniorCitizen": 0,
       "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
       "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
       "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
       "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}'
```

```json
{
  "churn": true,
  "prediction": "Yes",
  "churn_probability": 0.8562,
  "stay_probability": 0.1438,
  "risk_level": "hög",
  "requested_by": "ludvig"
}
```

`risk_level` är `"låg"` (< 0,5), `"medel"` (0,5–0,7) eller `"hög"` (≥ 0,7). Modellen säger `churn: true` när sannolikheten är ≥ 0,5.

**3. Flera kunder i samma anrop:**

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <TOKEN>" \
  -d '{"customers": [ {...kund 1...}, {...kund 2...} ]}'
```

```json
{
  "count": 2,
  "predictions": [
    {"churn": true,  "prediction": "Yes", "churn_probability": 0.8562, "stay_probability": 0.1438, "risk_level": "hög"},
    {"churn": false, "prediction": "No",  "churn_probability": 0.0117, "stay_probability": 0.9883, "risk_level": "låg"}
  ],
  "requested_by": "ludvig"
}
```

## Exempelanrop (Python requests)

```python
import requests

BASE = "http://127.0.0.1:5000"
token = requests.post(f"{BASE}/login", json={"username": "ludvig", "password": "churn123"}).json()["access_token"]

customer = {"tenure": 2, "MonthlyCharges": 70.7, "TotalCharges": 151.65, "SeniorCitizen": 0,
            "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check"}

r = requests.post(f"{BASE}/predict", json=customer, headers={"Authorization": f"Bearer {token}"})
print(r.status_code, r.json())
```

Ett komplett exempel finns i `api/example_request.py`. Kör det med `python api/example_request.py` medan servern är igång.

## Felhantering

Felaktig indata kraschar inte servern. Den ger ett begripligt felmeddelande i JSON:

| Situation | Status | Exempel på svar |
|---|---|---|
| Saknade fält, fel datatyp eller ogiltigt värde | **400** | `{"error": "Ogiltig indata.", "details": ["'tenure' måste vara ett tal, fick 'tio'", "'Contract' har ogiltigt värde 'Tio år'. Tillåtna värden: ['Month-to-month', 'One year', 'Two year']"]}` |
| Body är inte JSON | **400** | `{"error": "Body måste vara giltig JSON (Content-Type: application/json)."}` |
| Token saknas, är ogiltig eller har gått ut | **401** | `{"error": "Token saknas. Logga in via POST /login ..."}` |
| Fel användarnamn eller lösenord | **401** | `{"error": "Fel användarnamn eller lösenord."}` |
| Okänd endpoint | **404** | `{"error": "Not Found", ...}` |

Vid flera kunder anges vilken kund felet gäller, t.ex. `"kund 1: 'tenure' saknas"`.

## Tester

```bash
python -m pytest -q
```

Testerna i `tests/test_api.py` täcker alla endpoints, inloggning, prediktion för en och flera kunder, `null` i `TotalCharges` och felfallen (saknat fält, fel typ, ogiltig kategori, ej JSON, saknad token).
