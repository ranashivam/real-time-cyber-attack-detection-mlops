"""Compile the Day 11 six-stage Kubeflow CI/CD pipeline to YAML."""

import sys
from pathlib import Path

from kfp import compiler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ml_cicd_pipeline import cyber_attack_ml_cicd_pipeline

OUTPUT_DIR = PROJECT_ROOT / "compiled"
OUTPUT_FILE = OUTPUT_DIR / "cyber_attack_ml_cicd_pipeline.yaml"


# Compile the Python pipeline definition into a Kubeflow-compatible YAML package.
def compile_pipeline():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=cyber_attack_ml_cicd_pipeline,
        package_path=str(OUTPUT_FILE),
    )
    print("Six-stage CI/CD pipeline compiled successfully.")
    print(f"Output: {OUTPUT_FILE}")


# Execute the pipeline compilation process.
def main():
    compile_pipeline()


if __name__ == "__main__":
    main()