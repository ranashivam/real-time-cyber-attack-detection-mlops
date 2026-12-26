
import unittest

from components.model_validation import (
    EXPECTED_FEATURES,
    MODEL_THRESHOLD,
    validate_model_contract,
)


class TestModelContract(unittest.TestCase):

    def test_valid_model_contract(self):
        result = validate_model_contract(
            EXPECTED_FEATURES,
            MODEL_THRESHOLD,
        )
        self.assertEqual(result["model_contract_passed"], 1)

    def test_invalid_feature_is_rejected(self):
        invalid_features = EXPECTED_FEATURES.copy()
        invalid_features[-1] = "api_failure_rate"

        with self.assertRaises(ValueError):
            validate_model_contract(
                invalid_features,
                MODEL_THRESHOLD,
            )

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_model_contract(
                EXPECTED_FEATURES,
                -1,
            )


if __name__ == "__main__":
    unittest.main()
