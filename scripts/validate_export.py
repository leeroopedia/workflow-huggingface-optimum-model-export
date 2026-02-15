#!/usr/bin/env python3
"""
Validate an exported model against the original PyTorch model.

Loads the original model and the exported model, runs inference with
the same dummy inputs, and compares outputs using absolute tolerance.

Usage:
    python scripts/validate_export.py --model bert-base-uncased --exported-dir ./exported_model
    python scripts/validate_export.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.task_manager.resolver import resolve_task
from src.export_config.constructor import build_export_config
from src.model_loading.loader import load_model, determine_framework, apply_config_overrides
from src.dummy_inputs.generator import generate_dummy_inputs
from src.validation.validator import validate_outputs, ExportValidationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_validation(args: argparse.Namespace) -> None:
    """Run validation comparing original and exported model outputs.

    Args:
        args: Parsed command-line arguments.
    """
    model_name = args.model

    # Resolve task and framework
    task = args.task or resolve_task(model_name, token=args.token)
    framework = determine_framework(model_name, token=args.token)

    # Load model config
    from transformers import AutoConfig
    model_config = AutoConfig.from_pretrained(model_name, token=args.token)
    model_type = model_config.model_type

    # Build export config
    export_config = build_export_config(
        exporter="onnx",
        model_type=model_type,
        task=task,
        model_config=model_config,
        model_name=model_name,
    )

    # Load model
    model = load_model(
        task=task,
        model_name_or_path=model_name,
        framework=framework,
        token=args.token,
    )

    apply_config_overrides(model, export_config)

    # Generate dummy inputs
    dummy_inputs = generate_dummy_inputs(export_config, framework=framework)

    # Get reference outputs
    logger.info("Running reference model inference...")
    import torch
    with torch.no_grad():
        ref_outputs = model(**dummy_inputs)

    # Convert reference outputs to dict of numpy arrays
    ref_dict = {}
    if hasattr(ref_outputs, "keys"):
        for key in ref_outputs:
            ref_dict[key] = ref_outputs[key].detach().cpu().numpy()
    elif hasattr(ref_outputs, "_fields"):
        for field in ref_outputs._fields:
            value = getattr(ref_outputs, field)
            if value is not None:
                ref_dict[field] = value.detach().cpu().numpy()
    else:
        # Tuple output
        for i, output in enumerate(ref_outputs):
            if output is not None:
                ref_dict[f"output_{i}"] = output.detach().cpu().numpy()

    logger.info("Reference outputs: %s", list(ref_dict.keys()))

    # Check for exported ONNX model
    exported_dir = Path(args.exported_dir)
    onnx_files = list(exported_dir.glob("*.onnx"))

    if not onnx_files:
        logger.info(
            "No exported ONNX files found in %s. "
            "Showing reference output shapes for manual comparison:",
            exported_dir,
        )
        for name, arr in ref_dict.items():
            logger.info("  %s: shape=%s, dtype=%s", name, arr.shape, arr.dtype)
        logger.info(
            "\nTo create the exported model, run:\n"
            "  optimum-cli export onnx --model %s %s/",
            model_name, exported_dir,
        )
        return

    # If ONNX files exist, validate with ONNX Runtime
    try:
        import onnxruntime as ort
    except ImportError:
        logger.error("onnxruntime is required for validation. Install with: pip install onnxruntime")
        sys.exit(1)

    for onnx_file in onnx_files:
        logger.info("Validating: %s", onnx_file)
        session = ort.InferenceSession(str(onnx_file))

        # Prepare inputs for ONNX Runtime
        ort_inputs = {}
        session_input_names = {inp.name for inp in session.get_inputs()}
        for name, tensor in dummy_inputs.items():
            if name in session_input_names:
                ort_inputs[name] = tensor.detach().cpu().numpy()

        # Run ONNX inference
        ort_outputs_raw = session.run(None, ort_inputs)
        output_names = [out.name for out in session.get_outputs()]

        exported_dict = {}
        for name, arr in zip(output_names, ort_outputs_raw):
            exported_dict[name] = arr

        # Validate common outputs
        common_names = set(ref_dict.keys()) & set(exported_dict.keys())
        if common_names:
            common_ref = {k: ref_dict[k] for k in common_names}
            common_exp = {k: exported_dict[k] for k in common_names}

            try:
                validate_outputs(common_ref, common_exp, export_config)
                logger.info("PASSED: %s", onnx_file.name)
            except ExportValidationError as e:
                logger.error("FAILED: %s - %s", onnx_file.name, e)
        else:
            logger.warning(
                "No common output names between reference (%s) and exported (%s)",
                list(ref_dict.keys()), list(exported_dict.keys()),
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model ID or local path.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="ML task name. Auto-detected if not provided.",
    )
    parser.add_argument(
        "--exported-dir",
        type=str,
        default="./exported_model",
        help="Directory containing the exported ONNX model(s).",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace authentication token.",
    )

    args = parser.parse_args()
    run_validation(args)


if __name__ == "__main__":
    main()
