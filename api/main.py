
from pathlib import Path
from api.prediction_logger import log_prediction
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from prometheus_client import Counter
from prometheus_fastapi_instrumentator import Instrumentator


# --------------------------------------------------
# paths and model loading
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. Run the training pipeline first."
    )

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="ChurnOps API",
    description="Customer churn prediction API powered by machine learning.",
    version="1.0.0",
)


# --------------------------------------------------
# Prometheus custom metrics
# --------------------------------------------------

CHURN_PREDICTIONS = Counter(
    "churnops_predictions_total",
    "Total number of churn predictions",
    ["prediction"],
)


# Automatically collect HTTP request metrics
Instrumentator().instrument(app).expose(app)


# --------------------------------------------------
# Customer input schema
# --------------------------------------------------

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


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to ChurnOps API",
        "docs": "/docs",
        "metrics": "/metrics",
        "status": "running",
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
    }


# --------------------------------------------------
# Prediction endpoint
# --------------------------------------------------

@app.post("/predict")
@app.post("/predict")
def predict(customer: CustomerFeatures):
    try:
        # Convert customer input into a DataFrame
        customer_data = pd.DataFrame([customer.model_dump()])

        # Generate prediction
        prediction = model.predict(customer_data)[0]

        # Generate prediction probabilities
        probabilities = model.predict_proba(customer_data)[0]

        churn_probability = float(probabilities[1])

        # Convert model output into readable label
        prediction_label = (
            "Churn" if str(prediction) == "Yes" else "No Churn"
        )

        # Record the successful prediction
        log_prediction(
            customer_features=customer.model_dump(),
            prediction=prediction_label,
            churn_probability=churn_probability,
        )

        # Increment Prometheus prediction counter
        CHURN_PREDICTIONS.labels(
            prediction=prediction_label
        ).inc()

        return {
            "prediction": prediction_label,
            "churn_probability": round(churn_probability, 4),
            "model": "ChurnOps best_model",
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}",
        )