
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "data" / "processed" / "customer_churn_clean.csv"
REPORT_DIR = ROOT_DIR / "reports" / "drift"

PUSHGATEWAY_URL = "http://churnops-pushgateway:9091"


def run_drift_detection():
    print("Loading customer dataset...")

    df = pd.read_csv(DATA_PATH)
    features = df.drop(columns=["Churn"])

    reference_data = features.sample(
        frac=0.7,
        random_state=42
    ).copy()

    current_data = features.drop(
        reference_data.index
    ).copy()

    # Simulated customer behaviour changes
    current_data["MonthlyCharges"] = (
        current_data["MonthlyCharges"] * 1.25
    ).clip(upper=120)

    current_data["tenure"] = (
        current_data["tenure"] * 0.60
    ).round().clip(lower=0, upper=72).astype(int)

    current_data["Contract"] = "Month-to-month"

    print("Running Evidently...")

    report = Report(metrics=[DataDriftPreset()])
    result = report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result.save_html(str(REPORT_DIR / "latest_drift_report.html"))
    result.save_json(str(REPORT_DIR / "latest_drift_report.json"))

    report_data = result.dict()
    metrics = report_data.get("metrics", [])

    summary = next(
        metric for metric in metrics
        if metric.get("config", {}).get("type")
        == "evidently:metric_v2:DriftedColumnsCount"
    )

    drift_count = int(summary["value"]["count"])
    drift_share = float(summary["value"]["share"])
    threshold = float(summary["config"].get("drift_share", 0.5))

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

    dataset_drift.set(1 if drift_share >= threshold else 0)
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
        feature_threshold = float(config.get("threshold", 0.1))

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
