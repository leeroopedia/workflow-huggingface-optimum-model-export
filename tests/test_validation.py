"""Tests for the export validation module."""

import numpy as np
import pytest

from src.validation.validator import (
    validate_outputs,
    AtolError,
    ShapeError,
    OutputMatchError,
)


class MockExportConfig:
    """Minimal mock of an ExporterConfig for testing."""

    ATOL_FOR_VALIDATION = 1e-5
    ATOL_FOR_VALIDATION_FOR_EACH_OUTPUT = {}
    task = "text-classification"


@pytest.fixture
def config():
    return MockExportConfig()


class TestValidateOutputs:
    def test_matching_outputs_pass(self, config):
        ref = {"logits": np.array([1.0, 2.0, 3.0])}
        exp = {"logits": np.array([1.0, 2.0, 3.0])}
        assert validate_outputs(ref, exp, config) is True

    def test_within_tolerance_passes(self, config):
        ref = {"logits": np.array([1.0, 2.0, 3.0])}
        exp = {"logits": np.array([1.0 + 1e-6, 2.0 - 1e-6, 3.0 + 1e-7])}
        assert validate_outputs(ref, exp, config) is True

    def test_exceeds_tolerance_raises(self, config):
        ref = {"logits": np.array([1.0, 2.0, 3.0])}
        exp = {"logits": np.array([1.1, 2.0, 3.0])}
        with pytest.raises(AtolError):
            validate_outputs(ref, exp, config)

    def test_shape_mismatch_raises(self, config):
        ref = {"logits": np.array([1.0, 2.0, 3.0])}
        exp = {"logits": np.array([1.0, 2.0])}
        with pytest.raises(ShapeError):
            validate_outputs(ref, exp, config)

    def test_output_name_mismatch_raises(self, config):
        ref = {"logits": np.array([1.0])}
        exp = {"predictions": np.array([1.0])}
        with pytest.raises(OutputMatchError):
            validate_outputs(ref, exp, config)

    def test_multiple_outputs(self, config):
        ref = {
            "start_logits": np.array([0.1, 0.2]),
            "end_logits": np.array([0.3, 0.4]),
        }
        exp = {
            "start_logits": np.array([0.1 + 1e-7, 0.2]),
            "end_logits": np.array([0.3, 0.4 + 1e-8]),
        }
        assert validate_outputs(ref, exp, config) is True

    def test_per_output_tolerance(self, config):
        config.ATOL_FOR_VALIDATION_FOR_EACH_OUTPUT = {"logits": 0.5}
        ref = {"logits": np.array([1.0])}
        exp = {"logits": np.array([1.4])}
        # Should pass because per-output tolerance is 0.5
        assert validate_outputs(ref, exp, config) is True
