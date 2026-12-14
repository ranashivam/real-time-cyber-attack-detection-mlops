"""Day 12 deployed-model evaluation and MLflow metric logging.

The evaluation set is a versioned copy of the labelled Day 5 test set.
ANOMALY (is_anomaly=1) is the positive class.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path
from typing import List, Sequence

from kfp import dsl


NORMAL = "NORMAL"
ANOMALY = "ANOMALY"


def calculate_classification_metrics(
    y_true: Sequence[str], y_pred: Sequence[str]
) -> dict:
    """Calculate binary metrics with ANOMALY as the positive class."""
    if not y_true or not y_pred:
        raise ValueError("Ground-truth labels and predictions must not be empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must contain the same number of rows.")

    allowed = {NORMAL, ANOMALY}
    if set(y_true) - allowed:
        raise ValueError(f"Unsupported ground-truth labels: {sorted(set(y_true) - allowed)}")
    if set(y_pred) - allowed:
        raise ValueError(f"Unsupported prediction labels: {sorted(set(y_pred) - allowed)}")

    tp = sum(t == ANOMALY and p == ANOMALY for t, p in zip(y_true, y_pred))
    tn = sum(t == NORMAL and p == NORMAL for t, p in zip(y_true, y_pred))
    fp = sum(t == NORMAL and p == ANOMALY for t, p in zip(y_true, y_pred))
    fn = sum(t == ANOMALY and p == NORMAL for t, p in zip(y_true, y_pred))

    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    false_positive_rate = fp / (fp + tn) if fp + tn else 0.0

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "false_positive_rate": float(false_positive_rate),
        "evaluation_sample_count": len(y_true),
        "positive_class": ANOMALY,
        "confusion_matrix": {
            "labels": [NORMAL, ANOMALY],
            "matrix": [[tn, fp], [fn, tp]],
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
    }


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow==3.11.1", "kubernetes==29.0.0"],
)
def evaluate_deployed_model(
    inference_service_name: str,
    inference_namespace: str,
    tracking_uri: str,
    tracking_run_id: str,
    evaluation_dataset_url: str,
) -> str:
    """Call the deployed KServe model on labelled CSV rows and log metrics."""
    import csv
    import json
    import math
    import time
    import urllib.request
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from kubernetes import client, config
    from kubernetes.stream import portforward
    from mlflow.tracking import MlflowClient

    def compute_metrics(actual, predicted):
        if not actual or len(actual) != len(predicted):
            raise ValueError("Actual labels and predictions must be non-empty and equal in length.")
        tp = sum(a == "ANOMALY" and p == "ANOMALY" for a, p in zip(actual, predicted))
        tn = sum(a == "NORMAL" and p == "NORMAL" for a, p in zip(actual, predicted))
        fp = sum(a == "NORMAL" and p == "ANOMALY" for a, p in zip(actual, predicted))
        fn = sum(a == "ANOMALY" and p == "NORMAL" for a, p in zip(actual, predicted))
        accuracy = (tp + tn) / len(actual)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        return {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "false_positive_rate": float(fpr),
            "evaluation_sample_count": len(actual),
            "positive_class": "ANOMALY",
            "confusion_matrix": {
                "labels": ["NORMAL", "ANOMALY"],
                "matrix": [[tn, fp], [fn, tp]],
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            },
        }

    feature_names = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]
    required_columns = set(feature_names) | {"is_anomaly"}
    with urllib.request.urlopen(evaluation_dataset_url, timeout=30) as response:
        csv_text = response.read().decode("utf-8-sig")

    rows = list(csv.DictReader(csv_text.splitlines()))
    if not rows:
        raise ValueError("The evaluation CSV contains no data rows.")
    missing_columns = required_columns - set(rows[0].keys())
    if missing_columns:
        raise ValueError(f"Evaluation CSV is missing columns: {sorted(missing_columns)}")

    instances = []
    y_true = []
    for row_number, row in enumerate(rows, start=2):
        values = {}
        for feature in feature_names:
            try:
                value = float(row[feature])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric value for {feature} on CSV row {row_number}."
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite value for {feature} on CSV row {row_number}."
                )
            values[feature] = int(value) if value.is_integer() else value

        label = str(row["is_anomaly"]).strip()
        if label not in {"0", "1"}:
            raise ValueError(
                f"is_anomaly must be 0 or 1 on CSV row {row_number}; got {label!r}."
            )
        y_true.append("ANOMALY" if label == "1" else "NORMAL")
        instances.append(values)

    if set(y_true) != {"NORMAL", "ANOMALY"}:
        raise ValueError(
            "Evaluation data must contain both NORMAL and ANOMALY ground-truth labels."
        )

    def find_ready_predictor_pod(core_api):
        deadline = time.time() + 300
        selector = (
            f"serving.kserve.io/inferenceservice={inference_service_name},"
            "component=predictor"
        )
        while time.time() < deadline:
            pods = core_api.list_namespaced_pod(
                namespace=inference_namespace, label_selector=selector
            ).items
            for pod in pods:
                if pod.status.phase != "Running":
                    continue
                statuses = pod.status.container_statuses or []
                if statuses and all(item.ready for item in statuses):
                    return pod.metadata.name
            time.sleep(5)
        raise TimeoutError(
            f"No ready predictor pod found for {inference_service_name}."
        )

    def request_predictions(core_api, pod_name):
        payload = json.dumps({"instances": instances}, separators=(",", ":"))
        body = payload.encode("utf-8")
        path = f"/v1/models/{inference_service_name}:predict"
        forward = portforward(
            core_api.connect_get_namespaced_pod_portforward,
            pod_name,
            inference_namespace,
            ports="8080",
        )
        connection = None
        try:
            connection = forward.socket(8080)
            request = (
                f"POST {path} HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii") + body
            connection.sendall(request)

            response = bytearray()
            while True:
                chunk = connection.recv(65536)
                if not chunk:
                    break
                response.extend(chunk)

            header_end = response.find(b"\r\n\r\n")
            if header_end < 0:
                raise RuntimeError("Predictor returned an invalid HTTP response.")
            header_text = bytes(response[:header_end]).decode(
                "iso-8859-1", errors="replace"
            )
            status_line = header_text.split("\r\n", 1)[0]
            status_code = int(status_line.split()[1])
            response_body = bytes(response[header_end + 4:]).decode(
                "utf-8", errors="replace"
            )
            if status_code < 200 or status_code >= 300:
                raise RuntimeError(
                    f"KServe returned HTTP {status_code}: {response_body[:2000]}"
                )
            parsed = json.loads(response_body)
            predictions = parsed.get("predictions")
            if not isinstance(predictions, list):
                raise ValueError("KServe response does not contain a predictions list.")
            if len(predictions) != len(instances):
                raise ValueError(
                    f"KServe returned {len(predictions)} predictions for "
                    f"{len(instances)} evaluation rows."
                )
            labels = []
            for index, prediction in enumerate(predictions):
                label = prediction.get("prediction")
                if label not in {"NORMAL", "ANOMALY"}:
                    raise ValueError(
                        f"Unexpected prediction at index {index}: {label!r}"
                    )
                labels.append(label)
            return labels, response_body
        finally:
            if connection is not None:
                connection.close()
            forward.close()

    config.load_incluster_config()
    core_api = client.CoreV1Api()
    predictor_pod = find_ready_predictor_pod(core_api)
    print(f"Evaluating deployed model through predictor pod: {predictor_pod}")
    y_pred, raw_response = request_predictions(core_api, predictor_pod)

    metrics = compute_metrics(y_true, y_pred)
    client = MlflowClient(tracking_uri=tracking_uri)

    for name in (
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
    ):
        value = float(metrics[name])
        if not math.isfinite(value):
            raise ValueError(f"Metric {name} is not finite.")
        client.log_metric(tracking_run_id, name, value)

    client.log_metric(
        tracking_run_id,
        "evaluation_sample_count",
        int(metrics["evaluation_sample_count"]),
    )
    client.set_tag(tracking_run_id, "evaluation.status", "COMPLETED")
    client.set_tag(tracking_run_id, "evaluation.positive_class", "ANOMALY")
    client.set_tag(tracking_run_id, "evaluation.dataset", "Day5-labelled-test-v1.0.0")
    client.set_tag(tracking_run_id, "evaluation.model_endpoint", inference_service_name)

    with TemporaryDirectory() as directory:
        report_path = Path(directory) / "classification_evaluation.json"
        predictions_path = Path(directory) / "evaluation_predictions.csv"
        with predictions_path.open("w", newline="", encoding="utf-8") as predictions_file:
            writer = csv.writer(predictions_file)
            writer.writerow(["actual_label", "predicted_label"])
            writer.writerows(zip(y_true, y_pred))
        report_path.write_text(
            json.dumps(
                {
                    **metrics,
                    "dataset": "Day5/data/generated/v1.0.0/test.csv",
                    "prediction_response": json.loads(raw_response),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        client.log_artifact(
            tracking_run_id,
            str(report_path),
            artifact_path="model-evaluation",
        )
        client.log_artifact(
            tracking_run_id,
            str(predictions_path),
            artifact_path="model-evaluation",
        )

    print("MODEL EVALUATION METRICS")
    for name in (
        "accuracy", "precision", "recall", "f1_score",
        "false_positive_rate", "evaluation_sample_count",
    ):
        print(f"{name}: {metrics[name]}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(metrics["confusion_matrix"]["matrix"])
    print("MODEL_PERFORMANCE_EVALUATION_COMPLETED")
    return "MODEL_PERFORMANCE_EVALUATION_COMPLETED"
