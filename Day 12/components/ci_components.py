"""Six-stage Kubeflow components for the cyber-attack ML CI/CD workflow."""

from typing import List
from kfp import dsl


# Run deterministic unit tests for the network-event feature contract.
@dsl.component(base_image="python:3.11-slim", packages_to_install=["mlflow==3.11.1"])
def run_unit_tests(tracking_uri: str, tracking_run_id: str) -> str:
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

    from mlflow.tracking import MlflowClient
    from pathlib import Path
    import json
    import tempfile

    client = MlflowClient(tracking_uri=tracking_uri)
    report = {"stage": "unit_tests", "status": "FAILED", "checks": []}
    try:
        print("Starting network feature unit tests.")
        test_valid_features(); report["checks"].append("valid_features:passed")
        test_missing_features(); report["checks"].append("missing_features:passed")
        test_negative_features(); report["checks"].append("negative_features:passed")
        test_non_finite_features(); report["checks"].append("non_finite_features:passed")
        report["status"] = "PASSED"
        client.log_metric(tracking_run_id, "unit_tests_passed", 4)
        client.log_metric(tracking_run_id, "unit_tests_failed", 0)
        client.set_tag(tracking_run_id, "unit_tests.status", "PASSED")
        print("All unit tests passed.")
        return "UNIT_TESTS_PASSED"
    except Exception as error:
        report["error"] = str(error)
        try:
            client.log_metric(tracking_run_id, "unit_tests_passed", len(report["checks"]))
            client.log_metric(tracking_run_id, "unit_tests_failed", 1)
            client.set_tag(tracking_run_id, "unit_tests.status", "FAILED")
            client.set_tag(tracking_run_id, "pipeline.status", "FAILED_AT_UNIT_TESTS")
        except Exception as tracking_error:
            print(f"WARNING: Could not log unit-test failure to MLflow: {tracking_error}")
        raise
    finally:
        try:
            with tempfile.TemporaryDirectory() as directory:
                report_path = Path(directory) / "unit_test_report.json"
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                client.log_artifact(tracking_run_id, str(report_path), artifact_path="validation-reports")
        except Exception as tracking_error:
            print(f"WARNING: Could not upload unit-test report to MLflow: {tracking_error}")
        if report["status"] == "FAILED":
            try:
                client.set_terminated(tracking_run_id, status="FAILED")
            except Exception as tracking_error:
                print(f"WARNING: Could not finalize failed unit-test run: {tracking_error}")


# Validate the expected Autoencoder feature schema and anomaly threshold.
@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["mlflow==3.11.1"],
)
def validate_model_contract(
    feature_names: List[str], threshold: float, tracking_uri: str, tracking_run_id: str
) -> str:
    import math
    import json
    import tempfile
    from pathlib import Path
    from mlflow.tracking import MlflowClient

    expected_features = [
        "destination_port", "bytes_transferred", "connection_count",
        "failed_logins", "api_requests_per_minute",
    ]
    client = MlflowClient(tracking_uri=tracking_uri)
    report = {
        "stage": "model_contract_validation", "status": "FAILED",
        "expected_features": expected_features, "actual_features": feature_names,
        "threshold": threshold,
    }
    try:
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
        report["status"] = "PASSED"
        client.log_metric(tracking_run_id, "model_contract_passed", 1)
        client.log_metric(tracking_run_id, "model_contract_failed", 0)
        client.set_tag(tracking_run_id, "model_contract.status", "PASSED")
        print("PASS: Model feature schema.")
        print("PASS: Model anomaly threshold.")
        return "MODEL_VALIDATION_PASSED"
    except Exception as error:
        report["error"] = str(error)
        # Log the failure before re-raising so Kubeflow still marks this task failed.
        try:
            client.log_metric(tracking_run_id, "model_contract_passed", 0)
            client.log_metric(tracking_run_id, "model_contract_failed", 1)
            client.set_tag(tracking_run_id, "model_contract.status", "FAILED")
            client.set_tag(tracking_run_id, "pipeline.status", "FAILED_AT_MODEL_VALIDATION")
        except Exception as tracking_error:
            print(f"WARNING: Could not log model-contract failure to MLflow: {tracking_error}")
        raise
    finally:
        try:
            with tempfile.TemporaryDirectory() as directory:
                report_path = Path(directory) / "model_contract_report.json"
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                client.log_artifact(tracking_run_id, str(report_path), artifact_path="validation-reports")
        except Exception as tracking_error:
            print(f"WARNING: Could not upload model-contract report to MLflow: {tracking_error}")
        if report["status"] == "FAILED":
            try:
                client.set_terminated(tracking_run_id, status="FAILED")
            except Exception as tracking_error:
                print(f"WARNING: Could not finalize failed model-contract run: {tracking_error}")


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


# Verify predictions by port-forwarding directly to the ready predictor pod.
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
    from kubernetes import client, config
    from kubernetes.stream import portforward

    # Find a running and ready predictor pod belonging to this InferenceService.
    def find_ready_predictor_pod(core_api, namespace, service_name, timeout_seconds=300):
        deadline = time.time() + timeout_seconds
        selector = f"serving.kserve.io/inferenceservice={service_name},component=predictor"
        while time.time() < deadline:
            pods = core_api.list_namespaced_pod(
                namespace=namespace,
                label_selector=selector,
            ).items
            for pod in pods:
                if pod.status.phase != "Running":
                    continue
                statuses = pod.status.container_statuses or []
                if statuses and all(item.ready for item in statuses):
                    return pod.metadata.name
            time.sleep(5)
        raise TimeoutError(
            f"No ready predictor pod found for InferenceService {service_name}."
        )

    # Send one HTTP POST through a Kubernetes API port-forward socket.
    def post_prediction(core_api, pod_name, namespace, service_name, payload):
        path = f"/v1/models/{service_name}:predict"
        body = payload.encode("utf-8")
        forward = portforward(
            core_api.connect_get_namespaced_pod_portforward,
            pod_name,
            namespace,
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
                    header_text = bytes(response[:header_end]).decode(
                        "iso-8859-1", errors="replace"
                    )
                    for line in header_text.split("\r\n")[1:]:
                        if line.lower().startswith("content-length:"):
                            content_length = int(line.split(":", 1)[1].strip())
                            expected_total = header_end + 4 + content_length
                            break
                if expected_total is not None and len(response) >= expected_total:
                    break

            header_end = response.find(b"\r\n\r\n")
            if header_end < 0:
                raise RuntimeError("Predictor returned an invalid HTTP response.")
            headers = bytes(response[:header_end]).decode(
                "iso-8859-1", errors="replace"
            )
            status_line = headers.split("\r\n", 1)[0]
            try:
                status_code = int(status_line.split()[1])
            except (IndexError, ValueError) as error:
                raise RuntimeError(
                    f"Could not parse predictor HTTP status: {status_line}"
                ) from error
            response_body = bytes(response[header_end + 4:]).decode(
                "utf-8", errors="replace"
            )
            if status_code < 200 or status_code >= 300:
                raise RuntimeError(
                    f"Predictor returned HTTP {status_code}: {response_body}"
                )
            return response_body
        finally:
            if connection is not None:
                connection.close()
            forward.close()

    # Check that a prediction response contains the expected classification.
    def assert_prediction(response_text, expected_label):
        if expected_label not in response_text:
            raise RuntimeError(
                f"Expected {expected_label} in prediction response, got: {response_text}"
            )

    config.load_incluster_config()
    core_api = client.CoreV1Api()

    # Select the actual ready pod instead of routing through Knative Services.
    predictor_pod = find_ready_predictor_pod(
        core_api,
        inference_namespace,
        inference_service_name,
    )
    print(f"Using direct Kubernetes port-forward to predictor pod: {predictor_pod}")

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

    # Verify that ordinary network traffic is classified as NORMAL.
    normal_response = post_prediction(
        core_api,
        predictor_pod,
        inference_namespace,
        inference_service_name,
        normal_payload,
    )
    print(f"NORMAL RESPONSE: {normal_response}")
    assert_prediction(normal_response, "NORMAL")

    # Verify that suspicious network traffic is classified as ANOMALY.
    anomaly_response = post_prediction(
        core_api,
        predictor_pod,
        inference_namespace,
        inference_service_name,
        anomaly_payload,
    )
    print(f"ANOMALY RESPONSE: {anomaly_response}")
    assert_prediction(anomaly_response, "ANOMALY")

    print("PASS: Both KServe prediction checks succeeded through direct pod port-forward.")
    return "DEPLOYMENT_AND_PREDICTIONS_VERIFIED"
