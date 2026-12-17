
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from src.data.preprocessing import build_preprocessor


# ==========================================
# PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data/processed/customer_churn_clean.csv"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
MLFLOW_DB = ROOT_DIR / "mlflow.db"

MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB.as_posix()}"


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

EXPERIMENT_NAME = "ChurnOps-Customer-Churn"


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def train_models():

    print("\n===================================")
    print("       CHURNOPS ML PIPELINE")
    print("===================================\n")

    # --------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------

    print("Loading cleaned dataset...")

    df = pd.read_csv(DATA_PATH)

    print("Dataset shape:", df.shape)

    # --------------------------------------
    # 2. VALIDATE TARGET
    # --------------------------------------

    if "Churn" not in df.columns:
        raise ValueError("Target column 'Churn' not found!")

    X = df.drop(columns=["Churn"])

    y = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    if y.isnull().any():
        raise ValueError("Unexpected values found in Churn column")

    # --------------------------------------
    # 3. TRAIN / TEST SPLIT
    # --------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # --------------------------------------
    # 4. CONFIGURE MLFLOW
    # --------------------------------------

    # Configure SQLite-based MLflow tracking
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    # Create or select experiment
    mlflow.set_experiment(EXPERIMENT_NAME)

    print("MLflow tracking URI:", MLFLOW_TRACKING_URI)

    print("\nMLflow experiment configured.")

    # --------------------------------------
    # 5. DEFINE MODELS
    # --------------------------------------

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

    }

    # --------------------------------------
    # 6. TRAIN AND EVALUATE MODELS
    # --------------------------------------

    results = {}

    best_model = None
    best_model_name = None
    best_f1 = -1

    for name, algorithm in models.items():

        print("\n===================================")
        print(f"Training: {name}")
        print("===================================")

        # Build fresh preprocessing pipeline
        preprocessor = build_preprocessor(X_train)

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", algorithm)
        ])

        # Start MLflow experiment
        with mlflow.start_run(run_name=name):

            # Train model
            pipeline.fit(X_train, y_train)

            # Predictions
            predictions = pipeline.predict(X_test)

            probabilities = pipeline.predict_proba(X_test)[:, 1]

            # ----------------------------------
            # EVALUATION METRICS
            # ----------------------------------

            metrics = {

                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),

                "precision": float(
                    precision_score(y_test, predictions, zero_division=0)
                ),

                "recall": float(
                    recall_score(y_test, predictions, zero_division=0)
                ),

                "f1_score": float(
                    f1_score(y_test, predictions, zero_division=0)
                ),

                "roc_auc": float(
                    roc_auc_score(y_test, probabilities)
                )

            }

            results[name] = metrics

            # ----------------------------------
            # LOG PARAMETERS TO MLFLOW
            # ----------------------------------

            mlflow.log_param("model_name", name)

            mlflow.log_params({
                key: str(value)
                for key, value in algorithm.get_params().items()
            })

            mlflow.log_param("random_state", RANDOM_STATE)
            mlflow.log_param("test_size", TEST_SIZE)

            # ----------------------------------
            # LOG METRICS TO MLFLOW
            # ----------------------------------

            mlflow.log_metrics(metrics)

            # ----------------------------------
            # LOG TRAINED MODEL
            # ----------------------------------

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                skops_trusted_types=["sklearn.tree._tree.Tree"]
            )

            # ----------------------------------
            # PRINT RESULTS
            # ----------------------------------

            print("\nEvaluation Metrics:")

            for metric, value in metrics.items():
                print(f"{metric}: {value:.4f}")

            print("\nClassification Report:")

            print(
                classification_report(
                    y_test,
                    predictions,
                    target_names=["No Churn", "Churn"],
                    zero_division=0
                )
            )

            print("\nConfusion Matrix:")

            print(confusion_matrix(y_test, predictions))

            # ----------------------------------
            # SELECT BEST MODEL USING F1
            # ----------------------------------

            if metrics["f1_score"] > best_f1:

                best_f1 = metrics["f1_score"]
                best_model = pipeline
                best_model_name = name

    # --------------------------------------
    # 7. SAVE BEST MODEL
    # --------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "best_model.joblib"

    joblib.dump(best_model, model_path)

    # --------------------------------------
    # 8. SAVE EVALUATION REPORT
    # --------------------------------------

    report = {

        "best_model": best_model_name,

        "best_f1_score": best_f1,

        "model_selection_metric": "f1_score",

        "random_state": RANDOM_STATE,

        "test_size": TEST_SIZE,

        "training_records": len(X_train),

        "testing_records": len(X_test),

        "model_results": results

    }

    report_path = REPORT_DIR / "evaluation.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------
    # 9. FINAL SUMMARY
    # --------------------------------------

    print("\n===================================")
    print("       TRAINING COMPLETED")
    print("===================================")

    print("Best model:", best_model_name)

    print("Best F1-score:", round(best_f1, 4))

    print("Model saved:", model_path)

    print("Report saved:", report_path)

    print("\nMLflow experiment:", EXPERIMENT_NAME)

    print("\nRun MLflow UI using:")

    print(
        "mlflow ui --backend-store-uri ./mlruns "
        "--host 127.0.0.1 --port 5000"
    )


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    train_models()
