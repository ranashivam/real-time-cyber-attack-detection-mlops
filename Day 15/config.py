import os

# Use the local port of the existing KServe predictor.
# Override this value if your working port-forward uses another port.

INFERENCE_URL = os.getenv(
    "INFERENCE_URL",
    "http://localhost:8081/v1/models/cyber-attack-model:predict"
)

FEATURE_NAMES = [
    "destination_port",
    "bytes_transferred",
    "connection_count",
    "failed_logins",
    "api_requests_per_minute",
]

TOTAL_EVENTS = 30

EVENT_INTERVAL_SECONDS = 1.0

REQUEST_TIMEOUT_SECONDS = 5

QUEUE_MAX_SIZE = 100