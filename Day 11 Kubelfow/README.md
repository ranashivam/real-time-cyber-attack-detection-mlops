# Day 11 — End-to-End Kubeflow ML CI/CD

This version expands the previous three-stage pipeline into six stages:

1. Automated unit tests.
2. Model contract validation.
3. Build and push the Day 10 inference image using an in-cluster Kaniko Job.
4. Verify the pushed image manifest in the registry.
5. Create or update the KServe `cyber-attack-model` InferenceService.
6. Wait for readiness and send normal/anomaly prediction requests from an in-cluster verification Job.

## Existing environment retained

- KFP SDK: `2.4.0` (compile-only isolated environment)
- KServe: `0.14.1`
- KServe namespace: `kubeflow-user-example-com`
- InferenceService: `cyber-attack-model`
- Existing Day 10 Docker context: `Day 10/`

No host Python, MLflow, KServe, NumPy, or Kubernetes packages are upgraded by this project.

## One-time cluster prerequisites

The pipeline uses Kaniko to build and push the image to Docker Hub. This avoids requiring a Docker daemon or Docker socket inside Kubeflow pods. The same registry image is then pulled by KServe; `kind load docker-image` is not part of the release run.

1. Create a Docker Hub access token. Do not put the token in source files or pipeline parameters.
2. Create a Kubernetes Docker registry secret named `dockerhub-credentials` in `kubeflow-user-example-com`. The secret is used by Kaniko to push and by KServe to pull. If your Kubeflow run executes in a different namespace, create the same secret there too.
3. Apply `k8s/pipeline-rbac.yaml`. It grants the `pipeline-runner` service account permission to create/wait for build and verification Jobs and create/update the KServe InferenceService.
4. Ensure the GitHub repository and `feature/Day11` branch are reachable from the cluster's init container. The repository must contain the Day 10 Docker context.
5. Ensure the KFP run uses service account `pipeline-runner` in namespace `kubeflow-user-example-com`.

Example secret creation (run once; substitute your own values; never commit the token):

```bash
kubectl create secret docker-registry dockerhub-credentials \
  --docker-server=https://index.docker.io/v1/ \
  --docker-username='<DOCKERHUB_USERNAME>' \
  --docker-password='<DOCKERHUB_ACCESS_TOKEN>' \
  --docker-email='<EMAIL>' \
  -n kubeflow-user-example-com