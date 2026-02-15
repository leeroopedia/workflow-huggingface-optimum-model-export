"""Task and model resolution using the Optimum TasksManager.

This module wraps the TasksManager API to infer the ML task from a model
and retrieve the corresponding AutoModel class. It supports models from
transformers, diffusers, timm, and sentence_transformers.

Example:
    >>> from src.task_manager import resolve_task
    >>> task = resolve_task("bert-base-uncased")
    >>> print(task)
    'fill-mask'
"""

import logging
from typing import Optional, Union, List, Dict

from optimum.exporters.tasks import TasksManager

logger = logging.getLogger(__name__)


def resolve_task(
    model_name_or_path: str,
    subfolder: str = "",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[Union[bool, str]] = None,
    library_name: Optional[str] = None,
) -> str:
    """Infer the ML task for a given model.

    Uses the TasksManager registry to determine what task a model was
    trained for (e.g., text-classification, image-classification,
    text-generation).

    Args:
        model_name_or_path: HuggingFace Hub model ID or local path.
        subfolder: Subfolder within the model repo on the Hub.
        revision: Specific model version (branch, tag, or commit).
        cache_dir: Directory for cached model weights.
        token: HuggingFace authentication token.
        library_name: Force a specific library (transformers, diffusers, timm).

    Returns:
        The inferred task name string (e.g. "text-classification").

    Raises:
        ValueError: If the task cannot be inferred from the model.
    """
    logger.info("Inferring task for model: %s", model_name_or_path)

    kwargs = {
        "model": model_name_or_path,
        "subfolder": subfolder,
        "revision": revision,
        "token": token,
        "library_name": library_name,
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir

    task = TasksManager.infer_task_from_model(**kwargs)
    logger.info("Inferred task: %s", task)
    return task


def resolve_model_class(
    task: str,
    library_name: str = "transformers",
    framework: str = "pt",
) -> type:
    """Get the AutoModel class for a given task.

    Args:
        task: The ML task (e.g. "text-classification").
        library_name: The model library name.
        framework: Framework identifier ("pt" for PyTorch, "tf" for TensorFlow).

    Returns:
        The AutoModel class suitable for the given task.
    """
    logger.info("Resolving model class for task=%s, library=%s", task, library_name)
    return TasksManager.get_model_class_for_task(
        task=task,
        library_name=library_name,
        framework=framework,
    )


def get_supported_tasks(
    model_type: str,
    exporter: str = "onnx",
    library_name: Optional[str] = None,
) -> List[str]:
    """List supported export tasks for a model architecture.

    Args:
        model_type: The model architecture type (e.g. "bert", "gpt2").
        exporter: The export backend ("onnx", "tflite").
        library_name: The model library name.

    Returns:
        A list of supported task names.
    """
    logger.info("Getting supported tasks for model_type=%s, exporter=%s", model_type, exporter)
    task_mapping = TasksManager.get_supported_tasks_for_model_type(
        model_type=model_type,
        exporter=exporter,
        library_name=library_name,
    )
    tasks = list(task_mapping.keys())
    logger.info("Found %d supported tasks: %s", len(tasks), tasks)
    return tasks
