"""Compile the Video 12 Kubeflow pipeline using the installed KFP SDK."""
from pathlib import Path
import sys
from kfp import compiler
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.ml_cicd_pipeline import cyber_attack_ml_cicd_pipeline
OUTPUT = ROOT / "compiled" / "cyber_attack_ml_cicd_pipeline.yaml"
def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=cyber_attack_ml_cicd_pipeline, package_path=str(OUTPUT)
    )
    print(f"Compiled pipeline: {OUTPUT}")
if __name__ == "__main__":
    main()
