
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "processed" / "customer_churn_clean.csv"
REPORT_DIR = ROOT_DIR / "reports" / "drift"

REFERENCE_REPORT = REPORT_DIR / "data_drift_report.html"
SIMULATED_REPORT = REPORT_DIR / "simulated_drift_report.html"

def detect_data_drift():
    print("Loading reference dataset...")

    df = pd.read_csv(DATA_PATH)
    features = df.drop(columns=["Churn"])

    # Reference data represents the original customer population.
    reference_data = features.sample(
        frac=0.7,
        random_state=42
    ).copy()

    # Current data represents a changed customer population.
    current_data = features.drop(
        reference_data.index
    ).copy()

    print("Simulating customer behaviour changes...")

    # Simulate higher monthly charges.
    current_data["MonthlyCharges"] = (
        current_data["MonthlyCharges"] * 1.25
    ).clip(upper=120)

    # Simulate shorter customer tenure.
    current_data["tenure"] = (
        current_data["tenure"] * 0.60
    ).round().clip(lower=0, upper=72).astype(int)

    # Simulate a higher proportion of month-to-month contracts.
    current_data["Contract"] = "Month-to-month"

    print("Reference dataset:", reference_data.shape)
    print("Simulated current dataset:", current_data.shape)

    report = Report(
        metrics=[DataDriftPreset()]
    )

    print("Running drift detection...")

    result = report.run(
        reference_data=reference_data,
        current_data=current_data
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    result.save_html(str(SIMULATED_REPORT))

    result.save_json(
    str(REPORT_DIR / "simulated_drift_report.json")
    )

    print("\nSimulated drift detection completed!")
    print("Report saved to:", SIMULATED_REPORT)


if __name__ == "__main__":
    detect_data_drift()
