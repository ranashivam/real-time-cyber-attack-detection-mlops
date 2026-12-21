
# Day 14 - Integrated MLOps Automation

## Objective

Connect GitHub Actions, Kubeflow Pipelines and MLflow.

## Architecture

GitHub Push
    |
    v
GitHub Actions
    |
    v
Unit Tests and Model Contract Validation
    |
    v
Docker Build and Publish
    |
    v
Kubeflow Pipeline
    |
    v
Model Validation
    |
    v
MLflow Tracking

## Components

- model_validation.py: model contract validation
- mlflow_tracking.py: execution tracking
- integrated_pipeline.py: Kubeflow pipeline
- compile_pipeline.py: pipeline compilation
- trigger_kubeflow.py: pipeline submission
- day14-integrated-mlops.yml: CI/CD orchestration

## Metadata

- Git commit SHA
- GitHub workflow run ID
- Docker image tag
- Model version
- Model threshold

## Validation

Run:

python -m unittest discover -s tests -v

## Pipeline compilation

Run:

python scripts/compile_pipeline.py
