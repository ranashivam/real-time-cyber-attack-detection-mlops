import math
import random
import uuid
import time

from datetime import datetime, timezone

import requests

from config import (
    FEATURE_NAMES,
    INFERENCE_URL,
    REQUEST_TIMEOUT_SECONDS,
)


# --------------------------------------------------
# Generate synthetic network events
# --------------------------------------------------

def generate_event():

    scenario = random.choice([
        "normal",
        "normal",
        "normal",
        "anomaly",
    ])

    if scenario == "normal":

        features = {
            "destination_port": random.choice([80, 443, 8080]),
            "bytes_transferred": random.randint(100, 2000),
            "connection_count": random.randint(1, 8),
            "failed_logins": 0,
            "api_requests_per_minute": random.randint(1, 30),
        }

    else:

        features = {
            "destination_port": random.choice([22, 3389, 8080]),
            "bytes_transferred": random.randint(50000, 200000),
            "connection_count": random.randint(50, 150),
            "failed_logins": random.randint(10, 40),
            "api_requests_per_minute": random.randint(200, 500),
        }

    return {
        "event_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "features": features,
    }


# --------------------------------------------------
# Validate and prepare features
# --------------------------------------------------

def validate_event(event):

    if not isinstance(event, dict):
        raise ValueError("Event must be a dictionary")

    features = event.get("features")

    if not isinstance(features, dict):
        raise ValueError("Missing features object")

    missing = [
        name for name in FEATURE_NAMES
        if name not in features
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    values = []

    for name in FEATURE_NAMES:

        value = features[name]

        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric")

        try:
            value = float(value)

        except (TypeError, ValueError):
            raise ValueError(f"{name} must be numeric")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

        if value < 0:
            raise ValueError(f"{name} cannot be negative")

        values.append(value)

    return values


# --------------------------------------------------
# Call KServe inference API
# --------------------------------------------------


def call_inference_api(feature_values):

    instance = {
        name: value
        for name, value in zip(FEATURE_NAMES, feature_values)
    }

    payload = {
        "instances": [instance]
    }

    response = requests.post(
        INFERENCE_URL,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )

    response.raise_for_status()

    result = response.json()

    predictions = result.get("predictions")

    if not isinstance(predictions, list) or not predictions:
        raise ValueError("Invalid prediction response")

    prediction = predictions[0]

    if not isinstance(prediction, dict):
        raise ValueError("Invalid prediction object")

    label = prediction.get("prediction")

    if label not in ["NORMAL", "ANOMALY"]:
        raise ValueError(f"Unexpected prediction label: {label}")

    return prediction



# --------------------------------------------------
# Process one event
# --------------------------------------------------

def process_event(event):

    started = time.perf_counter()

    feature_values = validate_event(event)

    prediction = call_inference_api(feature_values)

    latency_ms = (
        time.perf_counter() - started
    ) * 1000

    return {
        "event_id": event.get("event_id", "unknown"),
        "prediction": prediction["prediction"],
        "anomaly_score": prediction.get("anomaly_score"),
        "latency_ms": latency_ms,
    }