"""Export validation against reference model outputs.

Compares the exported model's outputs with the original PyTorch model's
outputs to verify numerical correctness within tolerance. Uses per-output
absolute tolerance thresholds configured in the export configuration.

Example:
    >>> from src.validation import validate_outputs
    >>> is_valid = validate_outputs(
    ...     reference_outputs=ref_outs,
    ...     exported_outputs=exp_outs,
    ...     export_config=config,
    ... )
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class ExportValidationError(ValueError):
    """Raised when export validation fails."""
    pass


class ShapeError(ExportValidationError):
    """Output shape mismatch between reference and exported model."""
    pass


class AtolError(ExportValidationError):
    """Output values exceed absolute tolerance threshold."""
    pass


class OutputMatchError(ExportValidationError):
    """Output names do not match between reference and exported model."""
    pass


def _get_tolerance(
    export_config: Any,
    output_name: str,
) -> float:
    """Get the absolute tolerance for a specific output.

    Checks for per-output overrides first, then falls back to the
    default tolerance.

    Args:
        export_config: The ExporterConfig instance.
        output_name: Name of the output tensor.

    Returns:
        The absolute tolerance threshold.
    """
    # Check for per-output tolerance overrides
    per_output = getattr(export_config, "ATOL_FOR_VALIDATION_FOR_EACH_OUTPUT", {})
    if output_name in per_output:
        return per_output[output_name]

    # Fall back to default tolerance
    default_atol = getattr(export_config, "ATOL_FOR_VALIDATION", 1e-5)
    if isinstance(default_atol, dict):
        task = getattr(export_config, "task", "default")
        return default_atol.get(task, 1e-5)

    return default_atol


def validate_outputs(
    reference_outputs: Dict[str, np.ndarray],
    exported_outputs: Dict[str, np.ndarray],
    export_config: Any,
    strict_shape_check: bool = True,
) -> bool:
    """Validate exported model outputs against reference outputs.

    Performs three levels of validation:
    1. Output name matching
    2. Shape comparison
    3. Numerical comparison with absolute tolerance

    Args:
        reference_outputs: Dictionary of reference (PyTorch) model outputs.
        exported_outputs: Dictionary of exported model outputs.
        export_config: The ExporterConfig with tolerance settings.
        strict_shape_check: If True, raise on shape mismatches.

    Returns:
        True if all outputs pass validation.

    Raises:
        OutputMatchError: If output names don't match.
        ShapeError: If output shapes don't match (when strict).
        AtolError: If values exceed tolerance.
    """
    logger.info("Validating exported model outputs...")

    # Check output names match
    ref_names = set(reference_outputs.keys())
    exp_names = set(exported_outputs.keys())
    if ref_names != exp_names:
        missing = ref_names - exp_names
        extra = exp_names - ref_names
        msg = f"Output name mismatch. Missing: {missing}, Extra: {extra}"
        logger.error(msg)
        raise OutputMatchError(msg)

    all_passed = True
    for output_name in reference_outputs:
        ref = reference_outputs[output_name]
        exp = exported_outputs[output_name]
        atol = _get_tolerance(export_config, output_name)

        # Convert to numpy if needed
        if hasattr(ref, "detach"):
            ref = ref.detach().cpu().numpy()
        if hasattr(exp, "detach"):
            exp = exp.detach().cpu().numpy()

        ref = np.asarray(ref)
        exp = np.asarray(exp)

        # Shape validation
        if ref.shape != exp.shape:
            msg = (
                f"Shape mismatch for output '{output_name}': "
                f"reference={ref.shape}, exported={exp.shape}"
            )
            if strict_shape_check:
                raise ShapeError(msg)
            logger.warning(msg)
            all_passed = False
            continue

        # Numerical validation
        max_diff = np.max(np.abs(ref - exp))
        if max_diff > atol:
            msg = (
                f"Output '{output_name}' exceeds tolerance: "
                f"max_diff={max_diff:.6e}, atol={atol:.6e}"
            )
            logger.error(msg)
            raise AtolError(msg)

        logger.info(
            "  %s: OK (max_diff=%.6e, atol=%.6e)",
            output_name, max_diff, atol,
        )

    if all_passed:
        logger.info("All outputs passed validation")
    return all_passed
