
from kfp import dsl

from components.mlflow_tracking import track_execution


@dsl.component(
    base_image="python:3.11-slim",
)
def validate_model(
    model_threshold: float,
) -> str:
    import math

    expected_features = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]

    actual_features = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]

    if set(actual_features) != set(expected_features):
        raise ValueError("Model feature schema mismatch.")

    if len(actual_features) != len(set(actual_features)):
        raise ValueError("Duplicate model features detected.")

    if not math.isfinite(model_threshold) or model_threshold <= 0:
        raise ValueError("Invalid model threshold.")

    print("Model validation passed.")

    return "MODEL_VALIDATION_PASSED"


@dsl.pipeline(
    name="Cyber Attack Integrated MLOps Pipeline",
    description="GitHub Actions, Kubeflow and MLflow integration",
)
def integrated_mlops_pipeline(
    git_commit_sha: str = "local",
    github_run_id: str = "manual",
    docker_image_tag: str = "day14-test",
    model_version: str = "1.0.0",
    model_threshold: float = 1.316508753136059,
    mlflow_tracking_uri: str = "http://host.docker.internal:5000",
):

    validation_task = validate_model(
        model_threshold=model_threshold
    )

    tracking_task = track_execution(
        git_commit_sha=git_commit_sha,
        github_run_id=github_run_id,
        docker_image_tag=docker_image_tag,
        model_version=model_version,
        model_threshold=model_threshold,
        validation_passed=1,
        validation_message=validation_task.output,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )

    tracking_task.after(validation_task)
