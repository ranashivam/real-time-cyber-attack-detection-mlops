
from kfp import dsl


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "mlflow==2.9.2",
        "pandas",
        "scikit-learn",
        "requests",
        "kubernetes==29.0.0",
    ],
)
def track_execution(
    git_commit_sha: str,
    github_run_id: str,
    docker_image_tag: str,
    model_version: str,
    model_threshold: float,
    validation_passed: int,
    validation_message: str,
    mlflow_tracking_uri: str,
    inference_service_name: str,
    inference_namespace: str,
    test_data_url: str,
) -> None:

    import json
    import tempfile
    from pathlib import Path

    import mlflow
    import pandas as pd
    import requests

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )

    from kubernetes import client, config
    from kubernetes.stream import portforward

    FEATURES = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]

    # --------------------------------------------------
    # 1. Connect to MLflow
    # --------------------------------------------------

    mlflow.set_tracking_uri(mlflow_tracking_uri)

    mlflow.set_experiment(
        "Cyber-Attack-Detection-Day14"
    )

    # --------------------------------------------------
    # 2. Find the ready KServe predictor pod
    # --------------------------------------------------

    config.load_incluster_config()

    core_api = client.CoreV1Api()

    selector = (
        f"serving.kserve.io/inferenceservice={inference_service_name},"
        "component=predictor"
    )

    pods = core_api.list_namespaced_pod(
        namespace=inference_namespace,
        label_selector=selector,
    ).items

    ready_pods = [
        pod for pod in pods
        if pod.status.phase == "Running"
        and pod.status.container_statuses
        and all(
            container.ready
            for container in pod.status.container_statuses
        )
    ]

    if not ready_pods:
        raise RuntimeError(
            f"No ready predictor pod found for "
            f"{inference_service_name}."
        )

    predictor_pod = ready_pods[0].metadata.name

    print("KServe predictor pod:", predictor_pod)

    # --------------------------------------------------
    # 3. Send predictions through Kubernetes port-forward
    # --------------------------------------------------

    def post_prediction(payload):

        body = json.dumps(payload).encode("utf-8")

        forward = portforward(
            core_api.connect_get_namespaced_pod_portforward,
            predictor_pod,
            inference_namespace,
            ports="8080",
        )

        connection = None

        try:
            connection = forward.socket(8080)

            connection.settimeout(120)

            request = (
                f"POST /v1/models/{inference_service_name}:predict HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii") + body

            connection.sendall(request)

            response = bytearray()
            expected_total = None

            while True:

                chunk = connection.recv(65536)

                if not chunk:
                    break

                response.extend(chunk)

                header_end = response.find(b"\r\n\r\n")

                if header_end >= 0 and expected_total is None:

                    headers_text = bytes(
                        response[:header_end]
                    ).decode(
                        "iso-8859-1",
                        errors="replace",
                    )

                    for line in headers_text.split("\r\n")[1:]:

                        if line.lower().startswith("content-length:"):

                            content_length = int(
                                line.split(":", 1)[1].strip()
                            )

                            expected_total = (
                                header_end + 4 + content_length
                            )

                            break

                if (
                    expected_total is not None
                    and len(response) >= expected_total
                ):
                    break

            header_end = response.find(b"\r\n\r\n")

            if header_end < 0:
                raise RuntimeError(
                    "Invalid HTTP response from KServe."
                )

            headers_text = bytes(
                response[:header_end]
            ).decode(
                "iso-8859-1",
                errors="replace",
            )

            status_line = headers_text.split("\r\n", 1)[0]

            try:
                status_code = int(status_line.split()[1])
            except (IndexError, ValueError) as error:
                raise RuntimeError(
                    f"Unable to parse KServe HTTP response: {status_line}"
                ) from error

            response_body = bytes(
                response[header_end + 4:]
            ).decode(
                "utf-8",
                errors="replace",
            )

            if status_code < 200 or status_code >= 300:
                raise RuntimeError(
                    f"KServe returned HTTP {status_code}: "
                    f"{response_body}"
                )

            return json.loads(response_body)

        finally:

            if connection is not None:
                connection.close()

            forward.close()

    # --------------------------------------------------
    # 4. Download the evaluation dataset
    # --------------------------------------------------

    response = requests.get(
        test_data_url,
        timeout=60,
    )

    response.raise_for_status()

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_path = Path(temp_dir)

        dataset_path = temp_path / "test.csv"

        dataset_path.write_bytes(response.content)

        dataset = pd.read_csv(dataset_path)

        if len(dataset) != 300:
            raise ValueError(
                f"Expected 300 test records, "
                f"received {len(dataset)}."
            )

        required_columns = FEATURES + ["is_anomaly"]

        missing_columns = [
            column
            for column in required_columns
            if column not in dataset.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing dataset columns: {missing_columns}"
            )

        if dataset[required_columns].isnull().any().any():
            raise ValueError(
                "Evaluation dataset contains missing values."
            )

        X = dataset[FEATURES].copy()

        y_true = dataset["is_anomaly"].astype(int).tolist()

        if not set(y_true).issubset({0, 1}):
            raise ValueError(
                "is_anomaly must contain only 0 and 1."
            )

        # --------------------------------------------------
        # 5. Evaluate all 300 records using deployed KServe
        # --------------------------------------------------

        predictions = []
        anomaly_scores = []

        batch_size = 25

        for start in range(0, len(X), batch_size):

            batch = X.iloc[
                start:start + batch_size
            ]

            payload = {
                "instances": batch.to_dict(
                    orient="records"
                )
            }

            result = post_prediction(payload)

            batch_predictions = result.get("predictions")

            if not isinstance(batch_predictions, list):
                raise ValueError(
                    "KServe response does not contain "
                    "a predictions list."
                )

            if len(batch_predictions) != len(batch):
                raise ValueError(
                    "KServe returned an unexpected number "
                    "of predictions."
                )

            for item in batch_predictions:

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Unexpected prediction format: {item}"
                    )

                if "is_anomaly" in item:

                    predicted = int(
                        bool(item["is_anomaly"])
                    )

                elif "prediction" in item:

                    label = str(
                        item["prediction"]
                    ).upper()

                    if label in ("ANOMALY", "ATTACK", "1"):
                        predicted = 1

                    elif label in ("NORMAL", "0"):
                        predicted = 0

                    else:
                        raise ValueError(
                            f"Unknown prediction label: {label}"
                        )

                else:
                    raise ValueError(
                        "Prediction response is missing "
                        "is_anomaly or prediction."
                    )

                predictions.append(predicted)

                anomaly_scores.append(
                    item.get("anomaly_score")
                )

        if len(predictions) != 300:
            raise RuntimeError(
                f"Expected 300 predictions, "
                f"received {len(predictions)}."
            )

        print("Successfully evaluated all 300 records.")

        # --------------------------------------------------
        # 6. Calculate classification metrics
        # --------------------------------------------------

        accuracy = accuracy_score(
            y_true,
            predictions,
        )

        precision = precision_score(
            y_true,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_true,
            predictions,
            zero_division=0,
        )

        f1 = f1_score(
            y_true,
            predictions,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        )

        tn, fp, fn, tp = matrix.ravel()

        report = classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=["normal", "anomaly"],
            output_dict=True,
            zero_division=0,
        )

        metrics = {
            "model_validation_passed": float(validation_passed),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "threshold": float(model_threshold),
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        }

        # Per-class and aggregate classification metrics.
        for class_name in ("normal", "anomaly"):

            for metric_name in (
                "precision",
                "recall",
                "f1-score",
                "support",
            ):

                safe_name = metric_name.replace("-", "_")

                metrics[
                    f"classification_report_{class_name}_{safe_name}"
                ] = float(
                    report[class_name][metric_name]
                )

        for aggregate in ("macro avg", "weighted avg"):

            aggregate_name = aggregate.replace(" ", "_")

            for metric_name in (
                "precision",
                "recall",
                "f1-score",
                "support",
            ):

                safe_name = metric_name.replace("-", "_")

                metrics[
                    f"classification_report_{aggregate_name}_{safe_name}"
                ] = float(
                    report[aggregate][metric_name]
                )

        # --------------------------------------------------
        # 7. Create evaluation artifacts
        # --------------------------------------------------

        predictions_df = dataset.copy()

        predictions_df["predicted_is_anomaly"] = predictions

        predictions_df["anomaly_score"] = anomaly_scores

        predictions_df["model_threshold"] = model_threshold

        predictions_path = temp_path / "predictions.csv"

        predictions_df.to_csv(
            predictions_path,
            index=False,
        )

        confusion_path = temp_path / "confusion_matrix.csv"

        pd.DataFrame(
            matrix,
            index=["actual_normal", "actual_anomaly"],
            columns=[
                "predicted_normal",
                "predicted_anomaly",
            ],
        ).to_csv(confusion_path)

        report_path = temp_path / "classification_report.json"

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
            )

        summary_path = temp_path / "evaluation_summary.json"

        with summary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "total_records": len(dataset),
                    "normal_records": int(
                        sum(value == 0 for value in y_true)
                    ),
                    "anomaly_records": int(
                        sum(value == 1 for value in y_true)
                    ),
                    "predicted_normal": int(
                        sum(value == 0 for value in predictions)
                    ),
                    "predicted_anomaly": int(
                        sum(value == 1 for value in predictions)
                    ),
                    "metrics": metrics,
                },
                file,
                indent=4,
            )

        # --------------------------------------------------
        # 8. Log all metrics and artifacts to MLflow
        # --------------------------------------------------

        with mlflow.start_run(
            run_name=f"github-{github_run_id}"
        ) as run:

            mlflow.log_params({
                "git_commit_sha": git_commit_sha,
                "github_run_id": github_run_id,
                "docker_image_tag": docker_image_tag,
                "model_version": model_version,
                "model_threshold": model_threshold,
                "inference_service": inference_service_name,
                "evaluation_dataset": "test.csv",
                "evaluation_records": len(dataset),
                "evaluation_batch_size": batch_size,
            })

            mlflow.log_metrics(metrics)

            mlflow.set_tags({
                "validation_message": validation_message,
                "pipeline": "kubeflow",
                "source": "github-actions",
                "evaluation_source": "deployed-kserve-model",
                "evaluation_status": "completed",
            })

            mlflow.log_artifact(
                str(predictions_path),
                artifact_path="evaluation",
            )

            mlflow.log_artifact(
                str(confusion_path),
                artifact_path="evaluation",
            )

            mlflow.log_artifact(
                str(report_path),
                artifact_path="evaluation",
            )

            mlflow.log_artifact(
                str(summary_path),
                artifact_path="evaluation",
            )

            print("----------------------------------")
            print("MODEL EVALUATION COMPLETED")
            print("----------------------------------")
            print("Records:", len(dataset))
            print("Accuracy:", accuracy)
            print("Precision:", precision)
            print("Recall:", recall)
            print("F1 Score:", f1)
            print("Threshold:", model_threshold)
            print("True Negative:", tn)
            print("False Positive:", fp)
            print("False Negative:", fn)
            print("True Positive:", tp)
            print("----------------------------------")
            print("MLflow Run ID:", run.info.run_id)
            print("MLflow tracking completed.")
