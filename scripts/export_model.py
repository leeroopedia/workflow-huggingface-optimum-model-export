#!/usr/bin/env python3
"""
Export a Hugging Face model to an optimized inference format.

This is the main entry point for the model export workflow. It orchestrates
the full pipeline: task resolution, config construction, model loading,
optional decomposition, dummy input generation, and validation.

Usage:
    python scripts/export_model.py --model bert-base-uncased --format onnx
    python scripts/export_model.py --model t5-small --task text2text-generation --format onnx
    python scripts/export_model.py --model bert-base-uncased --format onnx --output ./exported
    python scripts/export_model.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.task_manager.resolver import resolve_task, get_supported_tasks
from src.export_config.constructor import build_export_config, get_config_constructor
from src.model_loading.loader import load_model, determine_framework, apply_config_overrides
from src.decomposition.splitter import decompose_model
from src.dummy_inputs.generator import generate_dummy_inputs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_export(args: argparse.Namespace) -> None:
    """Execute the full model export workflow.

    Args:
        args: Parsed command-line arguments.
    """
    model_name = args.model
    exporter = args.format
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Task and Model Resolution ──
    logger.info("=" * 60)
    logger.info("Step 1: Task and Model Resolution")
    logger.info("=" * 60)

    if args.task:
        task = args.task
        logger.info("Using specified task: %s", task)
    else:
        task = resolve_task(
            model_name,
            library_name=args.library,
            token=args.token,
            cache_dir=args.cache_dir,
        )

    framework = determine_framework(
        model_name,
        token=args.token,
        cache_dir=args.cache_dir,
    )
    logger.info("Task: %s, Framework: %s", task, framework)

    # ── Step 2: Export Configuration Construction ──
    logger.info("=" * 60)
    logger.info("Step 2: Export Configuration Construction")
    logger.info("=" * 60)

    # Load model config for export config construction
    from transformers import AutoConfig
    model_config = AutoConfig.from_pretrained(
        model_name,
        token=args.token,
        cache_dir=args.cache_dir,
    )
    model_type = model_config.model_type

    export_config = build_export_config(
        exporter=exporter,
        model_type=model_type,
        task=task,
        model_config=model_config,
        model_name=model_name,
        library_name=args.library,
        int_dtype=args.int_dtype,
        float_dtype=args.float_dtype,
    )

    logger.info("Export config class: %s", type(export_config).__name__)
    logger.info("Validation tolerance: %s", export_config.ATOL_FOR_VALIDATION)

    # ── Step 3: Model Loading and Preparation ──
    logger.info("=" * 60)
    logger.info("Step 3: Model Loading and Preparation")
    logger.info("=" * 60)

    model = load_model(
        task=task,
        model_name_or_path=model_name,
        framework=framework,
        token=args.token,
        cache_dir=args.cache_dir,
        library_name=args.library,
        device=args.device,
    )

    original_config_values = apply_config_overrides(model, export_config)
    logger.info("Model loaded and prepared for export")

    # ── Step 4: Model Decomposition ──
    logger.info("=" * 60)
    logger.info("Step 4: Model Decomposition")
    logger.info("=" * 60)

    library_name = args.library or "transformers"
    submodels = decompose_model(
        model=model,
        export_config=export_config,
        library_name=library_name,
        exporter=exporter,
        int_dtype=args.int_dtype,
        float_dtype=args.float_dtype,
    )

    if submodels is not None:
        logger.info("Model decomposed into %d components: %s", len(submodels), list(submodels.keys()))
        export_targets = submodels
    else:
        logger.info("Single-component model, no decomposition needed")
        export_targets = {"model": (model, export_config)}

    # ── Step 5: Dummy Input Generation ──
    logger.info("=" * 60)
    logger.info("Step 5: Dummy Input Generation and Tracing")
    logger.info("=" * 60)

    for component_name, (component_model, component_config) in export_targets.items():
        logger.info("Generating dummy inputs for component: %s", component_name)

        dummy_inputs = generate_dummy_inputs(
            export_config=component_config,
            framework=framework,
        )

        logger.info(
            "  Component '%s': %d inputs generated (%s)",
            component_name,
            len(dummy_inputs),
            list(dummy_inputs.keys()),
        )

        # Log shapes for each input
        for input_name, tensor in dummy_inputs.items():
            shape = getattr(tensor, "shape", "N/A")
            logger.info("    %s: shape=%s", input_name, shape)

    # ── Step 6: Export Validation Info ──
    logger.info("=" * 60)
    logger.info("Step 6: Export Validation Configuration")
    logger.info("=" * 60)

    for component_name, (_, component_config) in export_targets.items():
        atol = getattr(component_config, "ATOL_FOR_VALIDATION", 1e-5)
        per_output = getattr(component_config, "ATOL_FOR_VALIDATION_FOR_EACH_OUTPUT", {})
        logger.info(
            "  Component '%s': default_atol=%s, per_output_atol=%s",
            component_name, atol, per_output if per_output else "none",
        )

    # ── Summary ──
    logger.info("=" * 60)
    logger.info("Export Workflow Summary")
    logger.info("=" * 60)

    summary = {
        "model": model_name,
        "task": task,
        "framework": framework,
        "export_format": exporter,
        "model_type": model_type,
        "export_config_class": type(export_config).__name__,
        "components": list(export_targets.keys()),
        "output_directory": str(output_dir),
        "int_dtype": args.int_dtype,
        "float_dtype": args.float_dtype,
    }

    summary_path = output_dir / "export_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Summary written to: %s", summary_path)
    logger.info(json.dumps(summary, indent=2))
    logger.info("Export workflow completed successfully!")
    logger.info(
        "To perform the actual ONNX export, install optimum[exporters] and run:\n"
        "  optimum-cli export onnx --model %s %s/",
        model_name, output_dir,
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
        help="HuggingFace model ID or local path (e.g. 'bert-base-uncased').",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="ML task name. Auto-detected if not provided. "
             "Examples: text-classification, text-generation, image-classification.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "tflite"],
        help="Export format (default: onnx).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./exported_model",
        help="Output directory for the exported model (default: ./exported_model).",
    )
    parser.add_argument(
        "--library",
        type=str,
        default=None,
        choices=["transformers", "diffusers", "timm", "sentence_transformers"],
        help="Model library. Auto-detected if not provided.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device for model loading (e.g. 'cpu', 'cuda:0').",
    )
    parser.add_argument(
        "--int-dtype",
        type=str,
        default="int64",
        choices=["int64", "int32", "int8"],
        help="Integer dtype for export (default: int64).",
    )
    parser.add_argument(
        "--float-dtype",
        type=str,
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="Float dtype for export (default: fp32).",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="HuggingFace authentication token for private models.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Directory for caching downloaded models.",
    )

    args = parser.parse_args()
    run_export(args)


if __name__ == "__main__":
    main()
