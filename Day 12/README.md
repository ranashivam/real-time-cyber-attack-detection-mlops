# Video 12 — MLflow Experiment Tracking with Kubeflow Pipelines

This project is a separate Video 12 copy of the working Day 11 Kubeflow CI/CD pipeline. It adds MLflow experiment tracking and a labelled deployed-model evaluation stage without changing the existing Day 11 folder.

## Confirmed local connectivity

The Kubernetes connectivity test returned `OK` for `http://host.docker.internal:5000/health`. The pipeline uses `http://host.docker.internal:5000` as its MLflow tracking URI. Do not use `localhost` inside a Kubernetes component.

## Files

- `components/mlflow_tracking.py`: reusable KFP components that create the MLflow experiment run and mark a successful run complete.
- `components/ci_components.py`: existing CI/CD components. Unit-test and model-contract outcomes are logged to MLflow; JSON reports are uploaded as artifacts.
- `components/model_evaluation.py`: evaluates the deployed KServe endpoint against the versioned labelled test set and logs model-performance metrics to the same MLflow run.
- `pipeline/ml_cicd_pipeline.py`: orchestrates the CI/CD stages, deployed-model evaluation, and MLflow run lifecycle.
- `scripts/compile_pipeline.py`: compiles the KFP pipeline.
- `k8s/pipeline-rbac.yaml`: same namespace-scoped RBAC used by Day 11.
- `commands.txt`: Windows Git Bash commands and Kubeflow run parameters.

## What is recorded

The MLflow run is created before validation. Parameters include image repository/tag, threshold, feature schema, Git repository, branch, and supplied commit SHA. Tags include workflow name, status, Git details, and available KFP metadata. Unit-test and model-contract results are recorded as metrics and tags. Their JSON reports are uploaded under `validation-reports/`.

A successful MLflow run is marked `FINISHED` only after CI/CD, KServe smoke checks, and the labelled model-performance evaluation succeed. A unit-test or model-contract failure is recorded and the MLflow run is marked `FAILED` before the component re-raises the error. This is the failure path demonstrated in Video 12.

## Important limitation

Failures in the later Kaniko build, registry verification, KServe deployment, or prediction verification stages are not yet individually instrumented to mark the MLflow run `FAILED`. If one of those later stages fails, Kubeflow contains the authoritative task failure details, but the MLflow run may remain `RUNNING`. Do not claim that every possible downstream failure is finalized in MLflow. The two recording scenarios in Video 12 are the successful end-to-end run and the intentionally failed model-contract validation run.

## Versions and environment

- Pipeline compiler: `kfp==2.4.0` inside an isolated `python:3.11-slim` Docker container.
- MLflow client inside tracking components: `mlflow==3.11.1`.
- Existing MLflow server: reused at `http://host.docker.internal:5000`; it is not reinstalled or upgraded.
- Existing KServe and cluster resources: reused from Day 11.

The project does not upgrade or downgrade host Python, MLflow, KServe, NumPy, or Kubernetes packages. The compiler container is isolated from the Windows host Python environment.

## Run sequence

1. Start Docker Desktop and the existing MLflow server.
2. Confirm `curl http://localhost:5000/health` returns `OK`.
3. Confirm the Kubernetes pod connectivity check returns `OK`.
4. Compile using the complete command block in `commands.txt`.
5. Upload `compiled/cyber_attack_ml_cicd_pipeline.yaml` to Kubeflow as a new pipeline version.
6. Run once with the five valid feature names.
7. Run again with one deliberately invalid feature name, such as `invalid_feature`.
8. Compare both MLflow runs in the `Cyber-Attack-Detection-Kubeflow-CI-CD` experiment.

## Important recording notes

- Push the Day 12 source branch to GitHub before the successful run because the Kaniko job clones `git_ref` from the remote repository.
- Use a unique image tag for an actual new image build. Do not reuse a tag if you intend to publish different image contents.
- The failed validation run stops before image build and KServe deployment, so it does not publish or deploy an invalid image.
- Keep Docker Hub credentials in the existing Kubernetes secret; never put tokens in source files or pipeline parameters.


## Deployed model performance evaluation

The pipeline adds a model-evaluation stage after the KServe smoke checks and
before the MLflow run is marked successful. It evaluates the deployed endpoint
against the labelled Day 5 test dataset copied to `data/evaluation/test.csv` (300 rows: 270 normal and 30 anomaly).
The ground-truth column is `is_anomaly` (`0` = NORMAL, `1` = ANOMALY).

The component sends the five model features for all 300 records to KServe in one batch, then logs `accuracy`, `precision`, `recall`, `f1_score`,
`false_positive_rate`, and `evaluation_sample_count` to the same MLflow run. `ANOMALY` is the positive class.
It also uploads a `model-evaluation/classification_evaluation.json` artifact
containing the confusion matrix and evaluation metadata. These are new evaluation results from the deployed Day 12 model; they are not assumed to equal the earlier Day 5 training-time metrics.

The evaluation dataset URL defaults to the raw GitHub file on `feature/Day12`.
Keep that file committed and pushed before starting the Kubeflow run. Do not
replace ground-truth labels with model predictions.
