from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Real-Time ML Inference API",
    version="1.0"
)

# Load trained model
model = joblib.load("model.pkl")


# Input Schema
class CustomerData(BaseModel):
    tenure_months: int
    support_tickets: int
    monthly_spend_inr: float
    last_login_days: int
    plan_type: str


# Prediction Endpoint
@app.post("/predict")
def predict(data: CustomerData):

    input_data = pd.DataFrame([{
        "tenure_months": data.tenure_months,
        "support_tickets": data.support_tickets,
        "monthly_spend_inr": data.monthly_spend_inr,
        "last_login_days": data.last_login_days,
        "plan_type": data.plan_type
    }])

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(input_data)[0]

    return {
        "prediction": int(prediction),
        "churn_status": (
            "Churned" if prediction == 1
            else "Not Churned"
        ),
        "probabilities": {
            "not_churned": float(probability[0]),
            "churned": float(probability[1])
        }
    }


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running"
    }