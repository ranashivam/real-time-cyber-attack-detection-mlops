"""Reusable Kubeflow components for MLflow experiment tracking (Video 12)."""

from typing import List
from kfp import dsl


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow==3.11.1"],
)
def initialize_mlflow_run(
    tracking_uri: str,
    experiment_name: str,
    image_repository: str,
    image_tag: str,
    threshold: float,
    feature_names: List[str],
    git_repository: str,
    git_ref: str,
    git_commit: str,
) -> str:
    """Create an MLflow run and log the configuration before validation."""
    import os
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(experiment_name)
    else:
        experiment_id = experiment.experiment_id

    # KFP does not inject these environment variables consistently across all
    # installations, so explicit placeholders are used when unavailable.
    tags = {
        "workflow": "kubeflow-ml-cicd",
        "pipeline.status": "RUNNING",
        "git.repository": git_repository,
        "git.branch": git_ref,
        "git.commit": git_commit or "not-provided",
        "kubeflow.pipeline_run_id": os.getenv("KFP_RUN_ID", "not-injected-by-component"),
        "kubeflow.execution_name": os.getenv("KFP_EXECUTION_NAME", "not-injected-by-component"),
    }
    run = client.create_run(experiment_id=experiment_id, tags=tags)
    run_id = run.info.run_id

    parameters = {
        "image_repository": image_repository,
        "image_tag": image_tag,
        "model_threshold": str(threshold),
        "feature_schema": ",".join(feature_names),
        "git_repository": git_repository,
        "git_ref": git_ref,
        "git_commit": git_commit or "not-provided",
    }
    for key, value in parameters.items():
        client.log_param(run_id, key[:250], str(value)[:500])

    client.set_tag(run_id, "mlflow.runName", f"Kubeflow CI-CD {image_tag}")
    print(f"Created MLflow experiment run: {run_id}")
    return run_id


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow==3.11.1"],
)
def finish_mlflow_run(tracking_uri: str, tracking_run_id: str) -> str:
    """Mark the MLflow run successful after all six pipeline stages pass."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_tag(tracking_run_id, "pipeline.status", "SUCCEEDED")
    client.set_terminated(tracking_run_id, status="FINISHED")
    print(f"MLflow run {tracking_run_id} marked SUCCEEDED.")
    return "MLFLOW_RUN_FINISHED"
