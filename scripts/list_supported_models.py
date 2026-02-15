#!/usr/bin/env python3
"""
List supported models and tasks for the export workflow.

Queries the TasksManager registry to show which model architectures
and tasks are supported for a given export format.

Usage:
    python scripts/list_supported_models.py
    python scripts/list_supported_models.py --format onnx
    python scripts/list_supported_models.py --model-type bert
    python scripts/list_supported_models.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from optimum.exporters.tasks import TasksManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def list_all_models(exporter: str) -> None:
    """List all supported model types and their tasks.

    Args:
        exporter: Export backend name.
    """
    supported = TasksManager.get_supported_model_type_for_task(None, exporter)
    if not supported:
        # Fallback: iterate the internal registry
        supported_types = TasksManager._SUPPORTED_MODEL_TYPE
        print(f"\nSupported model types for '{exporter}' export:")
        print("-" * 60)

        count = 0
        for model_type, exporters in sorted(supported_types.items()):
            if exporter in exporters:
                tasks = list(exporters[exporter].keys())
                print(f"  {model_type:30s} -> {', '.join(tasks)}")
                count += 1

        print(f"\nTotal: {count} model types")
    else:
        print(f"\nSupported configurations for '{exporter}':")
        for item in sorted(supported):
            print(f"  {item}")


def list_model_tasks(model_type: str, exporter: str) -> None:
    """List supported tasks for a specific model type.

    Args:
        model_type: The model architecture type.
        exporter: Export backend name.
    """
    try:
        task_mapping = TasksManager.get_supported_tasks_for_model_type(
            model_type=model_type,
            exporter=exporter,
        )
        tasks = list(task_mapping.keys())
        print(f"\nSupported tasks for '{model_type}' with '{exporter}' export:")
        print("-" * 60)
        for task in sorted(tasks):
            print(f"  - {task}")
        print(f"\nTotal: {len(tasks)} tasks")
    except KeyError as e:
        print(f"\nModel type '{model_type}' not found in {exporter} registry.")
        print(f"Error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--format",
        type=str,
        default="onnx",
        choices=["onnx", "tflite"],
        help="Export format to query (default: onnx).",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default=None,
        help="Show tasks for a specific model type (e.g. 'bert', 'gpt2').",
    )

    args = parser.parse_args()

    if args.model_type:
        list_model_tasks(args.model_type, args.format)
    else:
        list_all_models(args.format)


if __name__ == "__main__":
    main()
