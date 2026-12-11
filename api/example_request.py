
import requests

BASE = "http://127.0.0.1:5000"

customer = {
    "tenure": 2, "MonthlyCharges": 70.7, "TotalCharges": 151.65, "SeniorCitizen": 0,
    "Partner": "No", "Dependents": "No", "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
}
loyal_customer = {**customer, "tenure": 70, "TotalCharges": 4900.0, "InternetService": "DSL",
                  "Contract": "Two year", "PaymentMethod": "Credit card (automatic)", "TechSupport": "Yes"}

# 1. Logga in och hämta token
token = requests.post(f"{BASE}/login", json={"username": "ludvig", "password": "churn123"}).json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

# 2. En kund
r = requests.post(f"{BASE}/predict", json=customer, headers=headers)
print("En kund:", r.status_code, r.json())

# 3. Flera kunder i samma anrop
r = requests.post(f"{BASE}/predict", json={"customers": [customer, loyal_customer]}, headers=headers)
print("Flera kunder:", r.status_code, r.json())

# 4. Felaktig indata ger 400
r = requests.post(f"{BASE}/predict", json={**customer, "Contract": "Tio år"}, headers=headers)
print("Felaktig indata:", r.status_code, r.json())
