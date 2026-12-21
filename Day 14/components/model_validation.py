
import math

EXPECTED_FEATURES = [
    "destination_port",
    "bytes_transferred",
    "connection_count",
    "failed_logins",
    "api_requests_per_minute",
]

MODEL_THRESHOLD = 1.316508753136059


def validate_model_contract(feature_names, threshold):
    if not isinstance(feature_names, list):
        raise ValueError("Feature names must be a list.")

    if len(feature_names) != len(set(feature_names)):
        raise ValueError("Duplicate features detected.")

    if set(feature_names) != set(EXPECTED_FEATURES):
        raise ValueError("Model feature schema mismatch.")

    if not math.isfinite(float(threshold)) or threshold <= 0:
        raise ValueError("Invalid model threshold.")

    return {
        "model_contract_passed": 1,
        "model_contract_failed": 0,
        "threshold": float(threshold),
    }
