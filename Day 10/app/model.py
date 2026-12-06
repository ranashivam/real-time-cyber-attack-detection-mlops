
"""
Custom KServe predictor using portable Autoencoder parameters.
"""

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from kserve import Model


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "model"
    / "model_parameters.json"
)


# Initialize the KServe predictor and prepare its model parameters.
class CyberAttackModel(Model):

    # Initialize the model name and load the portable model parameters.
    def __init__(self, name: str):
        super().__init__(name)

        self.parameters = None
        self.ready = False

        self.load()

    # Load and validate the exported Autoencoder parameters.
    def load(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model parameters not found: {MODEL_PATH}"
            )

        with MODEL_PATH.open("r", encoding="utf-8") as file:
            parameters = json.load(file)

        required_keys = {
            "weights",
            "biases",
            "scaler",
            "features",
            "threshold",
            "activation",
            "output_activation"
        }

        missing_keys = required_keys.difference(parameters.keys())

        if missing_keys:
            raise ValueError(
                f"Model parameters are missing: {sorted(missing_keys)}"
            )

        if len(parameters["weights"]) != len(parameters["biases"]):
            raise ValueError("Weight and bias layer counts do not match.")

        if parameters["activation"] != "relu":
            raise ValueError("Only ReLU hidden activation is supported.")

        if parameters["output_activation"] != "identity":
            raise ValueError("Only identity output activation is supported.")

        weights = [
            np.asarray(layer, dtype=np.float64)
            for layer in parameters["weights"]
        ]

        biases = [
            np.asarray(layer, dtype=np.float64)
            for layer in parameters["biases"]
        ]

        for index, (weight, bias) in enumerate(zip(weights, biases)):
            if weight.ndim != 2 or bias.ndim != 1:
                raise ValueError(
                    f"Invalid dimensions in neural network layer {index}."
                )

            if weight.shape[1] != bias.shape[0]:
                raise ValueError(
                    f"Weight and bias dimensions differ in layer {index}."
                )

            if index > 0 and weights[index - 1].shape[1] != weight.shape[0]:
                raise ValueError(
                    f"Neural network dimensions do not connect at layer {index}."
                )

        scaler_mean = np.asarray(
            parameters["scaler"]["mean"],
            dtype=np.float64
        )

        scaler_scale = np.asarray(
            parameters["scaler"]["scale"],
            dtype=np.float64
        )

        feature_count = len(parameters["features"])
        threshold = float(parameters["threshold"])

        if scaler_mean.shape != (feature_count,):
            raise ValueError("Scaler mean does not match the feature count.")

        if scaler_scale.shape != (feature_count,):
            raise ValueError("Scaler scale does not match the feature count.")

        if not np.isfinite(scaler_mean).all():
            raise ValueError("Scaler mean contains invalid values.")

        if not np.isfinite(scaler_scale).all() or np.any(scaler_scale <= 0):
            raise ValueError("Scaler scale contains invalid values.")

        if not np.isfinite(threshold):
            raise ValueError("Anomaly threshold must be finite.")

        if weights[0].shape[0] != feature_count:
            raise ValueError("Model input dimensions do not match features.")

        if weights[-1].shape[1] != feature_count:
            raise ValueError("Model output dimensions do not match features.")

        parameters["weights"] = weights
        parameters["biases"] = biases
        parameters["scaler_mean"] = scaler_mean
        parameters["scaler_scale"] = scaler_scale

        self.parameters = parameters
        self.ready = True

        print("Portable Autoencoder parameters loaded successfully.")
        print(f"Model features: {parameters['features']}")
        print(f"Anomaly threshold: {threshold}")
        print(f"Neural network layers: {len(weights)}")

    # Validate an incoming network activity record and arrange its features.
    def preprocess_instance(self, instance: Dict) -> np.ndarray:
        if not isinstance(instance, dict):
            raise ValueError(
                "Each prediction instance must be a JSON object."
            )

        feature_names = self.parameters["features"]

        missing_features = [
            feature for feature in feature_names
            if feature not in instance
        ]

        if missing_features:
            raise ValueError(
                f"Missing model features: {missing_features}"
            )

        values = []

        for feature in feature_names:
            try:
                value = float(instance[feature])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Feature '{feature}' must be numeric."
                ) from error

            if not np.isfinite(value):
                raise ValueError(
                    f"Feature '{feature}' must be finite."
                )

            values.append(value)

        input_array = np.asarray(
            [values],
            dtype=np.float64
        )

        return (
            input_array - self.parameters["scaler_mean"]
        ) / self.parameters["scaler_scale"]

    # Run the exported neural network using its learned weights and biases.
    def reconstruct(self, input_array: np.ndarray) -> np.ndarray:
        output = input_array

        for index, (weight, bias) in enumerate(
            zip(
                self.parameters["weights"],
                self.parameters["biases"]
            )
        ):
            output = np.matmul(output, weight) + bias

            if index < len(self.parameters["weights"]) - 1:
                output = np.maximum(output, 0)

        return output

    # Calculate the Autoencoder reconstruction error for one input record.
    def calculate_anomaly_score(self, input_array: np.ndarray) -> float:
        reconstructed_data = self.reconstruct(input_array)

        reconstruction_error = np.mean(
            np.square(input_array - reconstructed_data),
            axis=1
        )

        return float(reconstruction_error[0])

    # Process KServe V1 prediction requests and return anomaly predictions.
    async def predict(
        self,
        payload: Dict,
        headers: Optional[Dict[str, str]] = None,
        response_headers: Optional[Dict[str, str]] = None,
    ) -> Dict:

        if not self.ready:
            raise RuntimeError(
                "The approved Autoencoder model is not ready."
            )

        if not isinstance(payload, dict):
            raise ValueError("Prediction payload must be a JSON object.")

        instances = payload.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Request must contain a non-empty instances list."
            )

        predictions = []

        for instance in instances:
            input_array = self.preprocess_instance(instance)

            anomaly_score = self.calculate_anomaly_score(
                input_array
            )

            threshold = float(self.parameters["threshold"])
            is_anomaly = anomaly_score > threshold

            predictions.append(
                {
                    "prediction": (
                        "ANOMALY" if is_anomaly else "NORMAL"
                    ),
                    "is_anomaly": bool(is_anomaly),
                    "anomaly_score": anomaly_score,
                    "threshold": threshold
                }
            )

        return {
            "predictions": predictions
        }
