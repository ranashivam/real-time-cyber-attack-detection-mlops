"""Video 12: Kubeflow CI/CD, deployed-model evaluation, and MLflow tracking."""

from typing import List
from kfp import dsl

from components.mlflow_tracking import initialize_mlflow_run, finish_mlflow_run
from components.model_evaluation import evaluate_deployed_model
from components.ci_components import (
    run_unit_tests,
    validate_model_contract,
    build_docker_image,
    make_image_available,
    deploy_kserve,
    verify_deployment,
)


@dsl.pipeline(
    name="cyber-attack-detection-ci-cd-mlflow",
    description=(
        "Seven-stage cyber-attack ML CI/CD pipeline with MLflow tracking for "
        "configuration, validation results, and reports."
    ),
)
def cyber_attack_ml_cicd_pipeline(
    image_repository: str = "shivamrana28/cyber-attack-kserve",
    image_tag: str = "day12-v1.0.0",
    threshold: float = 1.316508753136059,
    feature_names: List[str] = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ],
    git_repository: str = "https://github.com/ranashivam/real-time-cyber-attack-detection-mlops.git",
    git_ref: str = "feature/Day12",
    git_commit: str = "",
    docker_config_secret: str = "dockerhub-credentials",
    inference_service_name: str = "cyber-attack-model",
    inference_namespace: str = "kubeflow-user-example-com",
    verification_namespace: str = "kubeflow-user-example-com",
    mlflow_tracking_uri: str = "http://host.docker.internal:5000",
    mlflow_experiment_name: str = "Cyber-Attack-Detection-Kubeflow-CI-CD",
    evaluation_dataset_url: str = "https://raw.githubusercontent.com/ranashivam/real-time-cyber-attack-detection-mlops/feature/Day12/Day%2012/data/evaluation/test.csv",
):
    # Start tracking before any validation component runs.
    tracking_task = initialize_mlflow_run(
        tracking_uri=mlflow_tracking_uri,
        experiment_name=mlflow_experiment_name,
        image_repository=image_repository,
        image_tag=image_tag,
        threshold=threshold,
        feature_names=feature_names,
        git_repository=git_repository,
        git_ref=git_ref,
        git_commit=git_commit,
    )
    tracking_task.set_caching_options(False)

    unit_test_task = run_unit_tests(
        tracking_uri=mlflow_tracking_uri,
        tracking_run_id=tracking_task.output,
    ).after(tracking_task)
    unit_test_task.set_caching_options(False)

    model_validation_task = validate_model_contract(
        feature_names=feature_names,
        threshold=threshold,
        tracking_uri=mlflow_tracking_uri,
        tracking_run_id=tracking_task.output,
    ).after(unit_test_task)
    model_validation_task.set_caching_options(False)

    image_build_task = build_docker_image(
        image_repository=image_repository,
        image_tag=image_tag,
        git_repository=git_repository,
        git_ref=git_ref,
        docker_config_secret=docker_config_secret,
        build_namespace=inference_namespace,
    ).after(model_validation_task)
    image_build_task.set_caching_options(False)

    image_available_task = make_image_available(
        image_reference=image_build_task.output,
        docker_config_secret=docker_config_secret,
        build_namespace=inference_namespace,
    ).after(image_build_task)
    image_available_task.set_caching_options(False)

    deployment_task = deploy_kserve(
        image_reference=image_build_task.output,
        inference_service_name=inference_service_name,
        inference_namespace=inference_namespace,
        image_pull_secret=docker_config_secret,
    ).after(image_available_task)
    deployment_task.set_caching_options(False)

    prediction_task = verify_deployment(
        inference_service_name=inference_service_name,
        inference_namespace=inference_namespace,
        verification_namespace=verification_namespace,
    ).after(deployment_task)
    prediction_task.set_caching_options(False)

    # Evaluate the deployed model against independently labelled test rows.
    evaluation_task = evaluate_deployed_model(
        inference_service_name=inference_service_name,
        inference_namespace=inference_namespace,
        tracking_uri=mlflow_tracking_uri,
        tracking_run_id=tracking_task.output,
        evaluation_dataset_url=evaluation_dataset_url,
        feature_names=feature_names,
    ).after(prediction_task)
    evaluation_task.set_caching_options(False)

    # Finish only after deployment checks and model evaluation both succeed.
    finish_task = finish_mlflow_run(
        tracking_uri=mlflow_tracking_uri,
        tracking_run_id=tracking_task.output,
    ).after(evaluation_task)
    finish_task.set_caching_options(False)
