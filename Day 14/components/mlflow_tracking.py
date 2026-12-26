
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
):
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

    FEATURES = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]

    # --------------------------------------------------
    # Connect to the existing MLflow server
    # --------------------------------------------------

    mlflow.set_tracking_uri(mlflow_tracking_uri)

    mlflow.set_experiment(
        "Cyber-Attack-Detection-Day14"
    )

    # --------------------------------------------------
    # Find the latest ready KServe predictor revision
    # --------------------------------------------------

    config.load_incluster_config()

    custom_api = client.CustomObjectsApi()

    service = custom_api.get_namespaced_custom_object(
        group="serving.kserve.io",
        version="v1beta1",
        namespace=inference_namespace,
        plural="inferenceservices",
        name=inference_service_name,
    )

    status = service.get("status", {})

    predictor_status = (
        status.get("components", {})
        .get("predictor", {})
    )

    ready_revision = (
        predictor_status.get("latestReadyRevision")
        or status.get("latestReadyRevisionName")
    )

    if not ready_revision:
        raise RuntimeError(
            "Could not find the latest ready KServe predictor revision."
        )

    predictor_host = (
        f"http://{ready_revision}."
        f"{inference_namespace}.svc.cluster.local"
    )

    prediction_url = (
        f"{predictor_host}/v1/models/"
        f"{inference_service_name}:predict"
    )

    print("KServe predictor:", prediction_url)

    # --------------------------------------------------
    # Download the evaluation dataset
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
                f"Expected 300 test records, found {len(dataset)}."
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

        if dataset["is_anomaly"].isna().any():
            raise ValueError(
                "Dataset contains missing actual labels."
            )

        X = dataset[FEATURES].copy()

        y_true = dataset["is_anomaly"].astype(int).tolist()

        if not set(y_true).issubset({0, 1}):
            raise ValueError(
                "is_anomaly must contain only 0 and 1."
            )

        # --------------------------------------------------
        # Send all 300 records to KServe in batches
        # --------------------------------------------------

        predictions = []
        anomaly_scores = []

        batch_size = 25

        for start in range(0, len(X), batch_size):

            batch = X.iloc[
                start:start + batch_size
            ]

            instances = batch.to_dict(
                orient="records"
            )

            payload = {
                "instances": instances
            }

            prediction_response = requests.post(
                prediction_url,
                json=payload,
                timeout=120,
            )

            prediction_response.raise_for_status()

            result = prediction_response.json()

            batch_predictions = result.get("predictions")

            if not isinstance(batch_predictions, list):
                raise ValueError(
                    "KServe response does not contain "
                    "a predictions list."
                )

            if len(batch_predictions) != len(instances):
                raise ValueError(
                    "KServe returned a different number of "
                    "predictions than submitted records."
                )

            for item in batch_predictions:

                if not isinstance(item, dict):
                    raise ValueError(
                        f"Unexpected prediction format: {item}"
                    )

                if "is_anomaly" in item:
                    predicted = int(bool(item["is_anomaly"]))

                elif "prediction" in item:
                    label = str(item["prediction"]).upper()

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

        if len(predictions) != len(dataset):
            raise RuntimeError(
                "Evaluation did not produce exactly "
                "300 predictions."
            )

        print("Successfully evaluated all 300 records.")

        # --------------------------------------------------
        # Calculate the original classification metrics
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
            "model_validation_passed": validation_passed,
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

        # Preserve detailed classification report metrics.
        for class_name in ("normal", "anomaly"):
            for metric_name in (
                "precision",
                "recall",
                "f1-score",
                "support",
            ):
                metrics[
                    f"classification_report_{class_name}_{metric_name.replace('-', '_')}"
                ] = float(report[class_name][metric_name])

        for metric_name in (
            "macro avg",
            "weighted avg",
        ):
            safe_name = metric_name.replace(" ", "_")

            for key in (
                "precision",
                "recall",
                "f1-score",
                "support",
            ):
                metrics[
                    f"classification_report_{safe_name}_{key.replace('-', '_')}"
                ] = float(report[metric_name][key])

        # --------------------------------------------------
        # Save evaluation artifacts
        # --------------------------------------------------

        predictions_df = dataset.copy()

        predictions_df["predicted_is_anomaly"] = predictions

        predictions_df["anomaly_score"] = anomaly_scores

        predictions_df["model_threshold"] = model_threshold

        predictions_path = (
            temp_path / "predictions.csv"
        )

        predictions_df.to_csv(
            predictions_path,
            index=False,
        )

        confusion_path = (
            temp_path / "confusion_matrix.csv"
        )

        pd.DataFrame(
            matrix,
            index=["actual_normal", "actual_anomaly"],
            columns=["predicted_normal", "predicted_anomaly"],
        ).to_csv(confusion_path)

        report_path = (
            temp_path / "classification_report.json"
        )

        with report_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        dataset_summary_path = (
            temp_path / "evaluation_summary.json"
        )

        with dataset_summary_path.open(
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
        # Record everything in one MLflow run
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
                str(dataset_summary_path),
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
            print("TN:", tn)
            print("FP:", fp)
            print("FN:", fn)
            print("TP:", tp)
            print("----------------------------------")
            print("MLflow Run ID:", run.info.run_id)
            print("MLflow tracking completed.")
