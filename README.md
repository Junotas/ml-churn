# Churn-API

Ett ML-projekt där jag förutsäger vilka kunder hos ett telekombolag som kommer att säga upp sitt abonnemang. Modellen tränas i en notebook och görs sedan tillgänglig via ett Flask-API med inloggning.

- **Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) från Kaggle, 7 043 kunder
- **Modell:** logistisk regression i en scikit-learn-pipeline
- **Resultat på testdata:** recall 0,78, precision 0,50, ROC-AUC 0,84

## Mappar

```
churn_projekt/
├── churn_projekt.ipynb   notebook med EDA, träning och utvärdering
├── data/                 datasetet
├── model/                sparad modell och modellinfo
├── api/                  Flask-API:t och ett exempelskript
├── tests/                tester för API:t
└── requirements.txt
```

## Installation

Kräver Python 3.11 eller nyare.

```bash
pip install -r requirements.txt
```

Versionen av scikit-learn är låst till 1.9.1, eftersom modellen är sparad med den versionen.

## Starta API:t

Kör från projektmappen:

```bash
python api/app.py
```

API:t startar på `http://127.0.0.1:5000`.

## Endpoints

| Metod | Endpoint | Beskrivning |
|---|---|---|
| GET | `/health` | Kollar att servern och modellen är igång |
| GET | `/model-info` | Visar modelltyp, features och testresultat |
| POST | `/login` | Loggar in och returnerar en token |
| POST | `/predict` | Gör en prediktion för en eller flera kunder (kräver token) |

Användare för inloggning: `ludvig` / `churn123`

## Exempel

Logga in först och spara token:

```bash
curl -X POST http://127.0.0.1:5000/login \
  -H "Content-Type: application/json" \
  -d '{"username": "ludvig", "password": "churn123"}'
```

Svar:

```json
{"access_token": "eyJhbGciOiJIUzI1NiIs...", "token_type": "Bearer", "expires_in": 3600}
```

Gör sedan en prediktion. Byt `<TOKEN>` mot din token:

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

Svar:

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

Vill man skicka flera kunder samtidigt lägger man dem i en lista: `{"customers": [ {...}, {...} ]}`.

Samma sak med Python finns i `api/example_request.py`.

## Indata

Alla 18 features behövs, alltså alla kolumner i datasetet utom `customerID`, `gender` och `Churn`. Värdena skickas precis som i CSV-filen, till exempel `"Contract": "One year"`. Pipelinen sköter all förbehandling. Vilka värden som är tillåtna för varje kolumn syns i `/model-info`.

## Felhantering

Om något är fel i anropet svarar API:t med ett felmeddelande i stället för att krascha:

- **400** om ett fält saknas, har fel typ eller har ett ogiltigt värde
- **401** om token saknas eller är ogiltig

## Tester

```bash
python -m pytest -q
```