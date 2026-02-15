"""Model loading and preparation for export.

Loads pretrained models and prepares them for the export process.
This includes framework detection, config overrides (e.g., disabling
use_cache for clean tracing), and placing the model in eval mode.

Example:
    >>> from src.model_loading import load_model
    >>> model = load_model("text-classification", "bert-base-uncased")
"""

import logging
from typing import Any, Dict, Optional, Union

from optimum.exporters.tasks import TasksManager

logger = logging.getLogger(__name__)


def determine_framework(
    model_name_or_path: str,
    subfolder: str = "",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    token: Optional[Union[bool, str]] = None,
) -> str:
    """Auto-detect whether to use PyTorch or TensorFlow for a model.

    Checks the model repository for available weight files to determine
    the appropriate framework.

    Args:
        model_name_or_path: HuggingFace Hub model ID or local path.
        subfolder: Subfolder within the model repo.
        revision: Specific model version.
        cache_dir: Cache directory for downloaded weights.
        token: HuggingFace authentication token.

    Returns:
        "pt" for PyTorch or "tf" for TensorFlow.
    """
    logger.info("Detecting framework for: %s", model_name_or_path)

    kwargs = {
        "model_name_or_path": model_name_or_path,
        "subfolder": subfolder,
        "revision": revision,
        "token": token,
    }
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir

    framework = TasksManager.determine_framework(**kwargs)
    logger.info("Detected framework: %s", framework)
    return framework


def load_model(
    task: str,
    model_name_or_path: str,
    subfolder: str = "",
    revision: Optional[str] = None,
    cache_dir: Optional[str] = None,
    framework: Optional[str] = None,
    token: Optional[Union[bool, str]] = None,
    device: Optional[Union[str, int]] = None,
    library_name: Optional[str] = None,
    **kwargs: Any,
) -> Any:
    """Load a pretrained model ready for export.

    Downloads the model from the HuggingFace Hub (or loads from a local
    directory), places it in eval mode, and applies any config overrides
    needed for export.

    Args:
        task: The ML task (e.g. "text-classification").
        model_name_or_path: HuggingFace Hub model ID or local path.
        subfolder: Subfolder within the model repo.
        revision: Specific model version.
        cache_dir: Cache directory for downloaded weights.
        framework: Framework to use ("pt" or "tf"). Auto-detected if None.
        token: HuggingFace authentication token.
        device: Target device for model loading.
        library_name: Model library name.
        **kwargs: Additional arguments passed to the model loader.

    Returns:
        A loaded pretrained model instance in eval mode.
    """
    logger.info("Loading model: task=%s, model=%s", task, model_name_or_path)

    load_kwargs = {
        "task": task,
        "model_name_or_path": model_name_or_path,
        "subfolder": subfolder,
        "revision": revision,
        "framework": framework,
        "token": token,
        "device": device,
        "library_name": library_name,
        **kwargs,
    }
    if cache_dir is not None:
        load_kwargs["cache_dir"] = cache_dir

    model = TasksManager.get_model_from_task(**load_kwargs)

    # Place model in eval mode for export
    if hasattr(model, "eval"):
        model.eval()
        logger.info("Model set to eval mode")

    logger.info("Model loaded: %s", type(model).__name__)
    return model


def apply_config_overrides(
    model: Any,
    export_config: Any,
) -> Dict[str, Any]:
    """Apply configuration overrides needed for export.

    Some models require config changes before export, such as disabling
    use_cache to ensure a clean trace without key-value caching.

    Args:
        model: The loaded pretrained model.
        export_config: The ExporterConfig instance.

    Returns:
        Dictionary of original config values that were overridden,
        for potential restoration after export.
    """
    original_values = {}

    overrides = export_config.values_override
    if overrides is not None:
        for key, value in overrides.items():
            if hasattr(model.config, key):
                original_values[key] = getattr(model.config, key)
                setattr(model.config, key, value)
                logger.info("Config override: %s = %s (was %s)", key, value, original_values[key])

    return original_values
