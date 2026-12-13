"""Six-stage Kubeflow CI/CD pipeline for cyber-attack model deployment."""

from typing import List

from kfp import dsl

from components.ci_components import (
    build_docker_image,
    deploy_kserve,
    make_image_available,
    run_unit_tests,
    validate_model_contract,
    verify_deployment,
)


# Orchestrate testing, image building, registry verification,
# KServe deployment, and prediction verification.
@dsl.pipeline(
    name="cyber-attack-detection-full-ci-cd",
    description=(
        "End-to-end CI/CD: unit tests, model contract validation, Docker build, "
        "registry verification, KServe deployment, and prediction verification."
    ),
)
def cyber_attack_ml_cicd_pipeline(
    image_repository: str = "",
    image_tag: str = "day11-v1.0.1",
    threshold: float = 1.316508753136059,
    feature_names: List[str] = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ],
    git_repository: str = (
        "https://github.com/ranashivam/"
        "real-time-cyber-attack-detection-mlops.git"
    ),
    git_ref: str = "feature/Day11",
    docker_config_secret: str = "dockerhub-credentials",
    inference_service_name: str = "cyber-attack-model",
    inference_namespace: str = "kubeflow-user-example-com",
    verification_namespace: str = "kubeflow-user-example-com",
):
    # Run automated unit tests before validating or releasing the model.
    unit_test_task = run_unit_tests()
    unit_test_task.set_caching_options(False)

    # Validate the model schema and threshold only after unit tests pass.
    model_validation_task = validate_model_contract(
        feature_names=feature_names,
        threshold=threshold,
    ).after(unit_test_task)
    model_validation_task.set_caching_options(False)

    # Build and push the Day 10 Docker image after successful model validation.
    image_build_task = build_docker_image(
        image_repository=image_repository,
        image_tag=image_tag,
        git_repository=git_repository,
        git_ref=git_ref,
        docker_config_secret=docker_config_secret,
        build_namespace=inference_namespace,
    ).after(model_validation_task)
    image_build_task.set_caching_options(False)

    # Confirm that the pushed image manifest can be retrieved from the registry.
    image_available_task = make_image_available(
        image_reference=image_build_task.output,
        docker_config_secret=docker_config_secret,
        build_namespace=inference_namespace,
    ).after(image_build_task)
    image_available_task.set_caching_options(False)

    # Deploy or update the KServe InferenceService after image verification.
    deployment_task = deploy_kserve(
        image_reference=image_build_task.output,
        inference_service_name=inference_service_name,
        inference_namespace=inference_namespace,
        image_pull_secret=docker_config_secret,
    ).after(image_available_task)
    deployment_task.set_caching_options(False)

    # Verify normal and anomalous predictions after KServe reports Ready.
    prediction_task = verify_deployment(
        inference_service_name=inference_service_name,
        inference_namespace=inference_namespace,
        verification_namespace=verification_namespace,
    ).after(deployment_task)
    prediction_task.set_caching_options(False)