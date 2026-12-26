import argparse
import os
import subprocess

from kfp import Client


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline-file", required=True)
    parser.add_argument("--commit-sha", required=True)
    parser.add_argument("--github-run-id", required=True)
    parser.add_argument("--image-tag", required=True)
    args = parser.parse_args()

    endpoint = os.environ["KUBEFLOW_ENDPOINT"]

    token = subprocess.check_output(
        [
            "kubectl",
            "create",
            "token",
            "default",
            "-n",
            "kubeflow-user-example-com",
            "--duration=10m",
        ],
        text=True,
    ).strip()

    client = Client(
        host=endpoint,
        existing_token=token,
        namespace="kubeflow-user-example-com",
    )

    run = client.create_run_from_pipeline_package(
        pipeline_file=args.pipeline_file,
        arguments={
            "git_commit_sha": args.commit_sha,
            "github_run_id": args.github_run_id,
            "docker_image_tag": args.image_tag,
            "model_version": "1.0.0",
            "model_threshold": 1.316508753136059,
            "mlflow_tracking_uri": "http://host.docker.internal:5000",
        },
        run_name=f"day14-{args.github_run_id}",
    )

    print("Kubeflow pipeline submitted.")
    print("Run ID:", run.run_id)


if __name__ == "__main__":
    main()
