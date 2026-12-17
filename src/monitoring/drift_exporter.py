
import time
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from prometheus_client import Gauge, start_http_server

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data" / "processed" / "customer_churn_clean.csv"
)

REPORT_DIR = ROOT_DIR / "reports" / "drift"

# Prometheus metrics
DATASET_DRIFT = Gauge(
    "churnops_dataset_drift_detected",
    "Overall dataset drift status",
)

DRIFTED_COLUMNS = Gauge(
    "churnops_drifted_columns",
    "Number of drifting features",
)

DRIFT_SHARE = Gauge(
    "churnops_drift_share",
    "Share of drifting features",
)

FEATURE_DRIFT_SCORE = Gauge(
    "churnops_feature_drift_score",
    "Drift score for each feature",
    ["feature"],
)

FEATURE_DRIFT_DETECTED = Gauge(
    "churnops_feature_drift_detected",
    "Feature drift status",
    ["feature"],
)


def run_drift_detection():
    print("\nLoading customer dataset...")

    df = pd.read_csv(DATA_PATH)
    features = df.drop(columns=["Churn"])

    # Reference customer population
    reference_data = features.sample(
        frac=0.7,
        random_state=42,
    ).copy()

    # Simulated current customer population
    current_data = features.drop(
        reference_data.index
    ).copy()

    # Simulate changes in customer behaviour
    current_data["MonthlyCharges"] = (
        current_data["MonthlyCharges"] * 1.25
    ).clip(upper=120)

    current_data["tenure"] = (
        current_data["tenure"] * 0.60
    ).round().clip(lower=0, upper=72).astype(int)

    current_data["Contract"] = "Month-to-month"

    print("Reference records:", len(reference_data))
    print("Current records:", len(current_data))

    print("Running Evidently drift detection...")

    report = Report(
        metrics=[DataDriftPreset()]
    )

    result = report.run(
        reference_data=reference_data,
        current_data=current_data,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Save fresh reports
    result.save_html(
        str(REPORT_DIR / "latest_drift_report.html")
    )

    result.save_json(
        str(REPORT_DIR / "latest_drift_report.json")
    )

    report_data = result.dict()
    metrics = report_data.get("metrics", [])

    summary = next(
        metric
        for metric in metrics
        if metric.get("config", {}).get("type")
        == "evidently:metric_v2:DriftedColumnsCount"
    )

    drift_count = int(summary["value"]["count"])
    drift_share = float(summary["value"]["share"])

    dataset_threshold = float(
        summary["config"].get("drift_share", 0.5)
    )

    DRIFTED_COLUMNS.set(drift_count)
    DRIFT_SHARE.set(drift_share)

    DATASET_DRIFT.set(
        1 if drift_share >= dataset_threshold else 0
    )

    for metric in metrics:
        config = metric.get("config", {})

        if config.get("type") != "evidently:metric_v2:ValueDrift":
            continue

        feature = config.get("column")

        if not feature:
            continue

        score = float(metric["value"])
        threshold = float(config.get("threshold", 0.1))

        FEATURE_DRIFT_SCORE.labels(
            feature=feature
        ).set(score)

        FEATURE_DRIFT_DETECTED.labels(
            feature=feature
        ).set(1 if score >= threshold else 0)

    print("Drift detection completed.")
    print("Drifting features:", drift_count)
    print("Drift share:", round(drift_share, 4))
    print("Dataset drift:", int(drift_share >= dataset_threshold))


if __name__ == "__main__":
    print("Starting ChurnOps Drift Exporter...")

    start_http_server(9101)

    while True:
        try:
            run_drift_detection()
        except Exception as error:
            print("Drift detection failed:", error)

        print("Next drift check in 60 seconds.")
        time.sleep(60)
