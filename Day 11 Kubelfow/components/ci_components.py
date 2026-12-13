"""Kubeflow components for the six-stage cyber-attack ML CI/CD workflow."""

from typing import List

from kfp import dsl


# Run deterministic unit tests for the network-event feature contract.
@dsl.component(base_image="python:3.11-slim")
def run_unit_tests() -> str:
    import math

    # Validate one network event against the five required model features.
    def validate_features(features):
        required_features = [
            "destination_port",
            "bytes_transferred",
            "connection_count",
            "failed_logins",
            "api_requests_per_minute",
        ]
        if not isinstance(features, dict):
            raise ValueError("Features must be a dictionary.")
        missing = [name for name in required_features if name not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        for name in required_features:
            value = features[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric.")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
        if not 0 <= features["destination_port"] <= 65535:
            raise ValueError("Invalid destination port.")
        return True

    # Confirm that a valid network event passes the feature checks.
    def test_valid_features():
        sample = {
            "destination_port": 443,
            "bytes_transferred": 1200,
            "connection_count": 5,
            "failed_logins": 0,
            "api_requests_per_minute": 20,
        }
        assert validate_features(sample) is True

    # Confirm that missing feature fields are rejected.
    def test_missing_features():
        try:
            validate_features({"destination_port": 443})
        except ValueError:
            return
        raise AssertionError("Missing features were not rejected.")

    # Confirm that negative feature values are rejected.
    def test_negative_features():
        sample = {
            "destination_port": 443,
            "bytes_transferred": 1200,
            "connection_count": 5,
            "failed_logins": -1,
            "api_requests_per_minute": 20,
        }
        try:
            validate_features(sample)
        except ValueError:
            return
        raise AssertionError("Negative features were not rejected.")

    # Confirm that non-finite feature values are rejected.
    def test_non_finite_features():
        sample = {
            "destination_port": 443,
            "bytes_transferred": float("inf"),
            "connection_count": 5,
            "failed_logins": 0,
            "api_requests_per_minute": 20,
        }
        try:
            validate_features(sample)
        except ValueError:
            return
        raise AssertionError("Non-finite feature values were not rejected.")

    print("Starting network feature unit tests.")
    test_valid_features()
    print("PASS: Valid network features.")
    test_missing_features()
    print("PASS: Missing feature validation.")
    test_negative_features()
    print("PASS: Negative feature validation.")
    test_non_finite_features()
    print("PASS: Non-finite feature validation.")
    print("All unit tests passed.")
    return "UNIT_TESTS_PASSED"


# Validate the expected Autoencoder feature schema and anomaly threshold.
@dsl.component(base_image="python:3.11-slim")
def validate_model_contract(feature_names: List[str], threshold: float) -> str:
    import math

    expected_features = [
        "destination_port",
        "bytes_transferred",
        "connection_count",
        "failed_logins",
        "api_requests_per_minute",
    ]
    print("Starting model contract validation.")
    if len(feature_names) != len(expected_features):
        raise ValueError("Unexpected number of model features.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Duplicate model features detected.")
    if set(feature_names) != set(expected_features):
        raise ValueError(
            f"Model feature schema mismatch. Expected {expected_features}; got {feature_names}."
        )
    if isinstance(threshold, bool) or not math.isfinite(float(threshold)):
        raise ValueError("Model threshold must be a finite number.")
    if threshold <= 0:
        raise ValueError("Model threshold must be positive.")
    print("PASS: Model feature schema.")
    print("PASS: Model anomaly threshold.")
    return "MODEL_VALIDATION_PASSED"


# Build and push the Day 10 inference image inside Kubernetes using Kaniko.
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["kubernetes==29.0.0"],
)
def build_docker_image(
    image_repository: str,
    image_tag: str,
    git_repository: str,
    git_ref: str,
    docker_config_secret: str,
    build_namespace: str,
) -> str:
    import re
    import time
    import uuid
    from kubernetes import client, config

    # Wait for a Kubernetes Job to finish and return its pod logs.
    def wait_for_job(batch_api, core_api, namespace, job_name, timeout_seconds=1200):
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            job = batch_api.read_namespaced_job(job_name, namespace)
            if job.status.succeeded:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    logs = core_api.read_namespaced_pod_log(
                        pods[0].metadata.name, namespace
                    )
                    print(logs)
                return
            if job.status.failed:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    print(core_api.read_namespaced_pod_log(
                        pods[0].metadata.name, namespace
                    ))
                raise RuntimeError(f"Kubernetes build job {job_name} failed.")
            time.sleep(10)
        raise TimeoutError(f"Timed out waiting for {job_name}.")

    if not image_repository or "REPLACE_WITH" in image_repository:
        raise ValueError(
            "Set image_repository to your Docker Hub repository, "
            "for example docker.io/USERNAME/cyber-attack-kserve."
        )
    if not re.fullmatch(r"[A-Za-z0-9._/-]+", image_tag):
        raise ValueError("Image tag contains unsupported characters.")

    image_reference = f"{image_repository.rstrip('/')}:{image_tag}"
    job_name = (
        f"kaniko-build-{re.sub('[^a-z0-9-]', '-', image_tag.lower())[:35]}-"
        f"{uuid.uuid4().hex[:5]}"
    )

    config.load_incluster_config()
    batch_api = client.BatchV1Api()
    core_api = client.CoreV1Api()

    job_body = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": job_name, "namespace": build_namespace},
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 3600,
            "activeDeadlineSeconds": 1500,
            "template": {
                "metadata": {"labels": {"app": job_name}},
                "spec": {
                    "restartPolicy": "Never",
                    "initContainers": [{
                        "name": "fetch-source",
                        "image": "alpine/git:2.45.2",
                        "command": ["sh", "-c"],
                        "args": [
                            "git clone --depth 1 --branch \"${GIT_REF}\" "
                            "\"${GIT_REPOSITORY}\" /workspace/repo"
                        ],
                        "env": [
                            {"name": "GIT_REF", "value": git_ref},
                            {"name": "GIT_REPOSITORY", "value": git_repository},
                        ],
                        "volumeMounts": [
                            {"name": "workspace", "mountPath": "/workspace"}
                        ],
                    }],
                    "containers": [{
                        "name": "kaniko",
                        "image": "gcr.io/kaniko-project/executor:v1.23.2",
                        "args": [
                            "--context=dir:///workspace/repo/Day 10",
                            "--dockerfile=/workspace/repo/Day 10/Dockerfile",
                            f"--destination={image_reference}",
                            "--snapshotMode=redo",
                            "--use-new-run",
                            "--cache=true",
                        ],
                        "volumeMounts": [
                            {"name": "workspace", "mountPath": "/workspace"},
                            {
                                "name": "docker-config",
                                "mountPath": "/kaniko/.docker",
                            },
                        ],
                    }],
                    "volumes": [
                        {"name": "workspace", "emptyDir": {}},
                        {
                            "name": "docker-config",
                            "secret": {
                                "secretName": docker_config_secret,
                                "items": [
                                    {
                                        "key": ".dockerconfigjson",
                                        "path": "config.json",
                                    }
                                ],
                            },
                        },
                    ],
                },
            },
        },
    }

    print(f"Starting in-cluster Kaniko build for {image_reference}")
    batch_api.create_namespaced_job(build_namespace, job_body)
    wait_for_job(batch_api, core_api, build_namespace, job_name)
    print(f"Docker image build and push completed: {image_reference}")
    return image_reference


# Verify that the newly pushed image manifest is available in the registry.
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["kubernetes==29.0.0"],
)
def make_image_available(
    image_reference: str,
    docker_config_secret: str,
    build_namespace: str,
) -> str:
    import time
    import uuid
    from kubernetes import client, config

    # Wait for the registry-inspection Job and display its output.
    def wait_for_job(batch_api, core_api, namespace, job_name, timeout_seconds=300):
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            job = batch_api.read_namespaced_job(job_name, namespace)
            if job.status.succeeded:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    print(core_api.read_namespaced_pod_log(
                        pods[0].metadata.name, namespace
                    ))
                return
            if job.status.failed:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    print(core_api.read_namespaced_pod_log(
                        pods[0].metadata.name, namespace
                    ))
                raise RuntimeError("Registry image verification failed.")
            time.sleep(5)
        raise TimeoutError("Timed out checking the pushed image.")

    config.load_incluster_config()
    batch_api = client.BatchV1Api()
    core_api = client.CoreV1Api()
    job_name = f"verify-image-{uuid.uuid4().hex[:8]}"

    job_body = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": job_name, "namespace": build_namespace},
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [{
                        "name": "crane",
                        "image": "gcr.io/go-containerregistry/crane:debug",
                        "command": ["/ko-app/crane", "manifest", image_reference],
                        "volumeMounts": [
                            {"name": "docker-config", "mountPath": "/root/.docker"}
                        ],
                    }],
                    "volumes": [{
                        "name": "docker-config",
                        "secret": {
                            "secretName": docker_config_secret,
                            "items": [
                                {
                                    "key": ".dockerconfigjson",
                                    "path": "config.json",
                                }
                            ],
                        },
                    }],
                }
            },
        },
    }

    batch_api.create_namespaced_job(build_namespace, job_body)
    wait_for_job(batch_api, core_api, build_namespace, job_name)
    print(f"Registry manifest verified: {image_reference}")
    return "IMAGE_AVAILABLE_IN_REGISTRY"


# Create or update the KServe InferenceService and wait until it is Ready.
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["kubernetes==29.0.0"],
)
def deploy_kserve(
    image_reference: str,
    inference_service_name: str,
    inference_namespace: str,
    image_pull_secret: str,
) -> str:
    import time
    from kubernetes import client, config

    config.load_incluster_config()
    custom_api = client.CustomObjectsApi()

    body = {
        "apiVersion": "serving.kserve.io/v1beta1",
        "kind": "InferenceService",
        "metadata": {
            "name": inference_service_name,
            "namespace": inference_namespace,
        },
        "spec": {
            "predictor": {
                "minReplicas": 1,
                "imagePullSecrets": [{"name": image_pull_secret}],
                "containers": [{
                    "name": "kserve-container",
                    "image": image_reference,
                    "imagePullPolicy": "Always",
                    "ports": [
                        {
                            "name": "http1",
                            "containerPort": 8080,
                            "protocol": "TCP",
                        }
                    ],
                    "resources": {
                        "requests": {"cpu": "250m", "memory": "512Mi"},
                        "limits": {"cpu": "1", "memory": "1Gi"},
                    },
                }],
            }
        },
    }

    group = "serving.kserve.io"
    version = "v1beta1"
    plural = "inferenceservices"

    try:
        custom_api.get_namespaced_custom_object(
            group, version, inference_namespace, plural, inference_service_name
        )
        custom_api.patch_namespaced_custom_object(
            group,
            version,
            inference_namespace,
            plural,
            inference_service_name,
            body,
        )
        print(f"Updated existing InferenceService {inference_service_name}.")
    except client.exceptions.ApiException as error:
        if error.status != 404:
            raise
        custom_api.create_namespaced_custom_object(
            group, version, inference_namespace, plural, body
        )
        print(f"Created InferenceService {inference_service_name}.")

    deadline = time.time() + 600
    while time.time() < deadline:
        service = custom_api.get_namespaced_custom_object(
            group, version, inference_namespace, plural, inference_service_name
        )
        conditions = service.get("status", {}).get("conditions", [])
        ready = next(
            (item for item in conditions if item.get("type") == "Ready"), None
        )
        if ready and ready.get("status") == "True":
            print("KServe InferenceService is Ready.")
            return "KSERVE_READY"
        if ready and ready.get("status") == "False":
            reason = ready.get("reason", "Unknown")
            message = ready.get("message", "No status message supplied.")
            print(f"KServe readiness: {reason}: {message}")
        time.sleep(10)

    raise TimeoutError(
        f"InferenceService {inference_service_name} did not become Ready "
        "within 10 minutes."
    )


# Run normal and anomalous prediction requests against the ready Knative revision.
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["kubernetes==29.0.0"],
)
def verify_deployment(
    inference_service_name: str,
    inference_namespace: str,
    verification_namespace: str,
) -> str:
    import time
    import uuid
    from kubernetes import client, config

    # Wait for the prediction-test Job and print its request and response logs.
    def wait_for_job(batch_api, core_api, namespace, job_name, timeout_seconds=300):
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            job = batch_api.read_namespaced_job(job_name, namespace)
            if job.status.succeeded:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    print(
                        core_api.read_namespaced_pod_log(
                            pods[0].metadata.name, namespace
                        )
                    )
                return
            if job.status.failed:
                pods = core_api.list_namespaced_pod(
                    namespace, label_selector=f"job-name={job_name}"
                ).items
                if pods:
                    print(
                        core_api.read_namespaced_pod_log(
                            pods[0].metadata.name, namespace
                        )
                    )
                raise RuntimeError("KServe prediction verification failed.")
            time.sleep(5)
        raise TimeoutError("Timed out waiting for prediction verification.")

    # Resolve the latest ready revision from the KServe InferenceService status.
    def get_ready_revision(custom_api, namespace, service_name):
        service = custom_api.get_namespaced_custom_object(
            "serving.kserve.io",
            "v1beta1",
            namespace,
            "inferenceservices",
            service_name,
        )
        status = service.get("status", {})
        predictor_status = status.get("components", {}).get("predictor", {})
        revision = (
            predictor_status.get("latestReadyRevision")
            or status.get("latestReadyRevisionName")
        )
        if not revision:
            raise RuntimeError(
                "KServe is Ready but its latest ready predictor revision "
                "could not be found in InferenceService status."
            )
        return revision

    config.load_incluster_config()
    batch_api = client.BatchV1Api()
    core_api = client.CoreV1Api()
    custom_api = client.CustomObjectsApi()
    job_name = f"predict-check-{uuid.uuid4().hex[:8]}"

    # Use the revision-specific Kubernetes Service to bypass the
    # cluster-local-gateway alias that returned Envoy HTTP 403 responses.
    ready_revision = get_ready_revision(
        custom_api, inference_namespace, inference_service_name
    )
    service_host = (
        f"{ready_revision}.{inference_namespace}.svc.cluster.local"
    )
    print(f"Verifying ready KServe revision directly: {service_host}")

    normal_payload = (
        '{"instances":[{"destination_port":443,"bytes_transferred":1200,'
        '"connection_count":5,"failed_logins":0,'
        '"api_requests_per_minute":20}]}'
    )
    anomaly_payload = (
        '{"instances":[{"destination_port":23,"bytes_transferred":95000,'
        '"connection_count":85,"failed_logins":25,'
        '"api_requests_per_minute":450}]}'
    )

    shell_script = (
        "set -eu; "
        f"URL='http://{service_host}/v1/models/"
        f"{inference_service_name}:predict'; "
        f"NORMAL=$(curl -fsS -H 'Content-Type: application/json' "
        f"-d '{normal_payload}' \"$URL\"); "
        "echo \"NORMAL RESPONSE: $NORMAL\"; "
        "echo \"$NORMAL\" | grep -q NORMAL; "
        f"ANOMALY=$(curl -fsS -H 'Content-Type: application/json' "
        f"-d '{anomaly_payload}' \"$URL\"); "
        "echo \"ANOMALY RESPONSE: $ANOMALY\"; "
        "echo \"$ANOMALY\" | grep -q ANOMALY; "
        "echo 'PASS: Both KServe prediction checks succeeded.'"
    )

    job_body = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": job_name,
            "namespace": verification_namespace,
        },
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "containers": [{
                        "name": "prediction-check",
                        "image": "curlimages/curl:8.10.1",
                        "command": ["sh", "-c", shell_script],
                    }],
                }
            },
        },
    }

    batch_api.create_namespaced_job(verification_namespace, job_body)
    wait_for_job(batch_api, core_api, verification_namespace, job_name)
    return "DEPLOYMENT_AND_PREDICTIONS_VERIFIED"