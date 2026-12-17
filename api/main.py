
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# add the project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

# load the trained model
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run the training pipeline first."
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="ChurnOps API",
    description="Customer churn prediction API powered by a machine learning model.",
    version="1.0.0",
)


# Input data expected by the model
class CustomerFeatures(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@app.get("/")
def home():
    return {
        "message": "Welcome to ChurnOps API",
        "docs": "/docs",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict(customer: CustomerFeatures):
    try:
        customer_data = pd.DataFrame([customer.model_dump()])

        prediction = model.predict(customer_data)[0]
        probabilities = model.predict_proba(customer_data)[0]

        churn_probability = float(probabilities[1])

        return {
            "prediction": "Churn" if str(prediction) == "Yes" else "No Churn",
            "churn_probability": round(churn_probability, 4),
            "model": "ChurnOps best_model",
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )
