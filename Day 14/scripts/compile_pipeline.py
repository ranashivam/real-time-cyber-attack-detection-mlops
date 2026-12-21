
import os
import sys

# Add the Day 14 project directory to Python's import path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, PROJECT_ROOT)

from kfp import compiler
from pipeline.integrated_pipeline import integrated_mlops_pipeline


def main():
    output_directory = os.path.join(
        PROJECT_ROOT,
        "compiled"
    )

    os.makedirs(output_directory, exist_ok=True)

    output_file = os.path.join(
        output_directory,
        "integrated_mlops_pipeline.yaml"
    )

    compiler.Compiler().compile(
        pipeline_func=integrated_mlops_pipeline,
        package_path=output_file,
    )

    print("Day 14 pipeline compiled successfully.")
    print("Output:", output_file)


if __name__ == "__main__":
    main()
