"""Export configuration construction.

Builds the exporter configuration for a given model, task, and backend.
The configuration class defines input/output tensor shapes, dynamic axes,
dummy input generator classes, and validation tolerances.

Example:
    >>> from src.export_config import build_export_config
    >>> from transformers import AutoConfig
    >>> config = AutoConfig.from_pretrained("bert-base-uncased")
    >>> export_cfg = build_export_config("onnx", "bert", "fill-mask", config)
"""

import logging
from typing import Any, Callable, Dict, Optional, Union

from transformers import PretrainedConfig

from optimum.exporters.tasks import TasksManager

logger = logging.getLogger(__name__)


def get_config_constructor(
    exporter: str,
    model: Optional[Any] = None,
    task: str = "default",
    model_type: Optional[str] = None,
    model_name: Optional[str] = None,
    exporter_config_kwargs: Optional[Dict[str, Any]] = None,
    library_name: Optional[str] = None,
) -> Callable:
    """Retrieve the export config constructor for a model/task pair.

    The constructor is a callable that, when invoked with a model config,
    produces the full ExporterConfig instance.

    Args:
        exporter: Export backend name ("onnx", "tflite").
        model: A loaded model instance (optional).
        task: The ML task name.
        model_type: Architecture type (e.g. "bert"). Required if model is None.
        model_name: Model name for logging/error messages.
        exporter_config_kwargs: Extra keyword arguments for the config class.
        library_name: The model library name.

    Returns:
        A callable ExportConfigConstructor.

    Raises:
        TasksManager.UnsupportedModel: If the model/task/exporter combination
            is not supported.
    """
    logger.info(
        "Getting config constructor: exporter=%s, task=%s, model_type=%s",
        exporter, task, model_type,
    )
    return TasksManager.get_exporter_config_constructor(
        exporter=exporter,
        model=model,
        task=task,
        model_type=model_type,
        model_name=model_name,
        exporter_config_kwargs=exporter_config_kwargs,
        library_name=library_name,
    )


def build_export_config(
    exporter: str,
    model_type: str,
    task: str,
    model_config: PretrainedConfig,
    model: Optional[Any] = None,
    model_name: Optional[str] = None,
    exporter_config_kwargs: Optional[Dict[str, Any]] = None,
    library_name: Optional[str] = None,
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
) -> Any:
    """Build a complete export configuration for a model.

    This is the high-level function that retrieves the config constructor
    and invokes it with the model's pretrained config to produce the
    final ExporterConfig instance.

    Args:
        exporter: Export backend name ("onnx", "tflite").
        model_type: Architecture type (e.g. "bert", "gpt2").
        task: The ML task name (e.g. "text-classification").
        model_config: The model's PretrainedConfig instance.
        model: A loaded model instance (optional, used for auto-detection).
        model_name: Model name for logging.
        exporter_config_kwargs: Extra kwargs for the config class.
        library_name: The model library name.
        int_dtype: Integer dtype for export ("int64", "int32", "int8").
        float_dtype: Float dtype for export ("fp32", "fp16", "bf16").

    Returns:
        An ExporterConfig instance ready for export.
    """
    constructor = get_config_constructor(
        exporter=exporter,
        model=model,
        task=task,
        model_type=model_type,
        model_name=model_name,
        exporter_config_kwargs=exporter_config_kwargs,
        library_name=library_name,
    )

    export_config = constructor(
        model_config,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
    )

    logger.info(
        "Built export config: class=%s, inputs=%s",
        type(export_config).__name__,
        list(export_config.inputs.keys()) if hasattr(export_config, 'inputs') else "N/A",
    )
    return export_config
