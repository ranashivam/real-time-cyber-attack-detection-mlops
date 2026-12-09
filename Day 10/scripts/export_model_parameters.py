
"""
Export the approved Autoencoder's learned parameters for KServe inference.
"""

import json
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SOURCE_MODEL = (
    PROJECT_ROOT
    / "artifacts"
    / "model"
    / "approved_model.joblib"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "artifacts"
    / "model"
    / "model_parameters.json"
)


# Load the original approved model bundle from the Day 9 artifact.
def load_approved_model():
    if not SOURCE_MODEL.exists():
        raise FileNotFoundError(
            f"Approved model not found: {SOURCE_MODEL}"
        )

    return joblib.load(SOURCE_MODEL)


# Convert NumPy arrays into JSON-compatible Python lists.
def convert_array(array):
    return array.tolist()


# Extract the learned neural network and scaler parameters.
def build_parameter_bundle(model_bundle):
    model = model_bundle["model"]
    scaler = model_bundle["scaler"]

    return {
        "model_type": "MLPRegressor",
        "hidden_layer_sizes": list(model.hidden_layer_sizes),
        "activation": model.activation,
        "output_activation": model.out_activation_,
        "weights": [
            convert_array(weights)
            for weights in model.coefs_
        ],
        "biases": [
            convert_array(biases)
            for biases in model.intercepts_
        ],
        "scaler": {
            "mean": convert_array(scaler.mean_),
            "scale": convert_array(scaler.scale_)
        },
        "features": model_bundle["features"],
        "threshold": float(model_bundle["threshold"])
    }


# Save the portable model parameters as a JSON artifact.
def export_model_parameters():
    model_bundle = load_approved_model()

    parameters = build_parameter_bundle(model_bundle)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(parameters, file, indent=2)

    print("Model parameters exported successfully.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Features: {parameters['features']}")
    print(f"Threshold: {parameters['threshold']}")
    print(f"Weight layers: {len(parameters['weights'])}")


# Run the model parameter export process.
def main():
    export_model_parameters()


if __name__ == "__main__":
    main()
