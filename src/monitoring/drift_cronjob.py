
import json
import os
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "customer_churn_clean.csv"

PREDICTIONS_PATH = (
    ROOT_DIR / "data" / "monitoring" / "predictions.jsonl"
)

REPORT_DIR = ROOT_DIR / "reports" / "drift"

PUSHGATEWAY_URL = os.getenv(
    "PUSHGATEWAY_URL",
    "http://churnops-pushgateway:9091"
)

MINIMUM_PREDICTIONS = 30

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def load_prediction_data():
    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Prediction data not found: {PREDICTIONS_PATH}"
        )

    records = []

    with PREDICTIONS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            records.append(record["features"])

    if len(records) < MINIMUM_PREDICTIONS:
        raise ValueError(
            f"Not enough predictions for drift detection. "
            f"Found {len(records)}, need at least "
            f"{MINIMUM_PREDICTIONS}."
        )

    current_data = pd.DataFrame(records)

    missing_columns = set(FEATURE_COLUMNS) - set(current_data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing prediction features: {sorted(missing_columns)}"
        )

    return current_data[FEATURE_COLUMNS]


def run_drift_detection():
    print("Loading reference dataset...")

    reference_df = pd.read_csv(DATA_PATH)
    reference_data = reference_df[FEATURE_COLUMNS].copy()

    print("Loading real prediction data...")

    current_data = load_prediction_data()

    print("Reference records:", len(reference_data))
    print("Current prediction records:", len(current_data))

    print("Running Evidently...")

    report = Report(metrics=[DataDriftPreset()])

    result = report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result.save_html(
        str(REPORT_DIR / "latest_drift_report.html")
    )

    result.save_json(
        str(REPORT_DIR / "latest_drift_report.json")
    )

    report_data = result.dict()
    metrics = report_data.get("metrics", [])

    summary = next(
        metric for metric in metrics
        if metric.get("config", {}).get("type")
        == "evidently:metric_v2:DriftedColumnsCount"
    )

    drift_count = int(summary["value"]["count"])
    drift_share = float(summary["value"]["share"])
    threshold = float(
        summary["config"].get("drift_share", 0.5)
    )

    registry = CollectorRegistry()

    dataset_drift = Gauge(
        "churnops_dataset_drift_detected",
        "Overall dataset drift status",
        registry=registry
    )

    drifted_columns = Gauge(
        "churnops_drifted_columns",
        "Number of drifting features",
        registry=registry
    )

    drift_share_metric = Gauge(
        "churnops_drift_share",
        "Share of drifting features",
        registry=registry
    )

    feature_score = Gauge(
        "churnops_feature_drift_score",
        "Drift score for each feature",
        ["feature"],
        registry=registry
    )

    feature_detected = Gauge(
        "churnops_feature_drift_detected",
        "Feature drift status",
        ["feature"],
        registry=registry
    )

    dataset_drift.set(
        1 if drift_share >= threshold else 0
    )

    drifted_columns.set(drift_count)
    drift_share_metric.set(drift_share)

    for metric in metrics:
        config = metric.get("config", {})

        if config.get("type") != "evidently:metric_v2:ValueDrift":
            continue

        feature = config.get("column")

        if not feature:
            continue

        score = float(metric["value"])
        feature_threshold = float(
            config.get("threshold", 0.1)
        )

        feature_score.labels(feature=feature).set(score)

        feature_detected.labels(feature=feature).set(
            1 if score >= feature_threshold else 0
        )

    print("Pushing metrics to Pushgateway...")

    push_to_gateway(
        PUSHGATEWAY_URL,
        job="churnops-drift-detection",
        registry=registry
    )

    print("Drift detection completed.")
    print("Drifting features:", drift_count)
    print("Drift share:", round(drift_share, 4))


if __name__ == "__main__":
    run_drift_detection()
