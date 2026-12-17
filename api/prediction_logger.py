
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]

# Can be overridden later for Kubernetes persistent storage.
LOG_PATH = Path(
    os.getenv(
        "CHURNOPS_PREDICTION_LOG",
        str(ROOT_DIR / "data" / "monitoring" / "predictions.jsonl"),
    )
)

logger = logging.getLogger(__name__)


def log_prediction(customer_features, prediction, churn_probability):
    """
    Append one successful prediction to the JSONL data store.
    Customer identifiers are not collected.
    """

    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "features": customer_features,
            "prediction": prediction,
            "churn_probability": round(float(churn_probability), 4),
            "model": "ChurnOps best_model",
        }

        with LOG_PATH.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    except OSError:
        logger.exception("Failed to save prediction data")
        raise
