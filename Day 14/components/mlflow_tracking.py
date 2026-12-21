
from kfp import dsl


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow==2.9.2"],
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
):
    import mlflow

    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("Cyber-Attack-Detection-Day14")

    with mlflow.start_run(
        run_name=f"github-{github_run_id}"
    ) as run:

        mlflow.log_params({
            "git_commit_sha": git_commit_sha,
            "github_run_id": github_run_id,
            "docker_image_tag": docker_image_tag,
            "model_version": model_version,
            "model_threshold": model_threshold,
        })

        mlflow.log_metrics({
            "model_validation_passed": validation_passed,
        })

        mlflow.set_tag(
            "validation_message",
            validation_message
        )

        mlflow.set_tag("pipeline", "kubeflow")
        mlflow.set_tag("source", "github-actions")

        print("MLflow tracking completed.")
        print("MLflow Run ID:", run.info.run_id)
