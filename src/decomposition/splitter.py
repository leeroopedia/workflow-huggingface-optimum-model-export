"""Model decomposition for multi-component architectures.

Handles splitting compound models into individually exportable submodels:
- Encoder-decoder models -> encoder + decoder (+ decoder-with-past)
- Decoder-only models -> model (+ model-with-past)
- Diffusion pipelines -> text_encoder + unet + vae_encoder + vae_decoder + ...

Each submodel receives its own export configuration for independent export.

Example:
    >>> from src.decomposition import decompose_model
    >>> submodels = decompose_model(model, export_config, library_name="transformers")
"""

import logging
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


def get_encoder_decoder_models(
    model: Any,
    export_config: Any,
) -> Dict[str, Tuple[Any, Any]]:
    """Split an encoder-decoder model into exportable components.

    Decomposes models like T5, BART, MarianMT into separate encoder
    and decoder submodels.

    Args:
        model: An encoder-decoder pretrained model.
        export_config: The base ExporterConfig for the model.

    Returns:
        Dictionary mapping component names to (submodel, submodel_config) tuples.
        Keys typically include "encoder_model", "decoder_model", and optionally
        "decoder_with_past_model".
    """
    from optimum.exporters.utils import get_encoder_decoder_models_for_export

    logger.info("Decomposing encoder-decoder model: %s", type(model).__name__)
    models_and_configs = get_encoder_decoder_models_for_export(model, export_config)
    logger.info("Encoder-decoder components: %s", list(models_and_configs.keys()))
    return models_and_configs


def get_decoder_models(
    model: Any,
    export_config: Any,
) -> Dict[str, Tuple[Any, Any]]:
    """Split a decoder-only model into exportable components.

    For causal language models that support past key-values, this produces
    a base model and optionally a model-with-past variant.

    Args:
        model: A decoder-only pretrained model.
        export_config: The base ExporterConfig for the model.

    Returns:
        Dictionary mapping component names to (submodel, submodel_config) tuples.
    """
    from optimum.exporters.utils import get_decoder_models_for_export

    logger.info("Decomposing decoder-only model: %s", type(model).__name__)
    models_and_configs = get_decoder_models_for_export(model, export_config)
    logger.info("Decoder components: %s", list(models_and_configs.keys()))
    return models_and_configs


def get_diffusion_models(
    pipeline: Any,
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
    exporter: str = "onnx",
) -> Dict[str, Tuple[Any, Any]]:
    """Decompose a diffusion pipeline into exportable submodels.

    Splits Stable Diffusion and similar pipelines into their constituent
    components: text encoders, UNet/transformer, VAE encoder, VAE decoder,
    safety checker, etc.

    Args:
        pipeline: A diffusers DiffusionPipeline instance.
        int_dtype: Integer data type for the export.
        float_dtype: Float data type for the export.
        exporter: Export backend name.

    Returns:
        Dictionary mapping component names to (module, config) tuples.
        Example keys: "text_encoder", "unet", "vae_encoder", "vae_decoder".
    """
    from optimum.exporters.utils import get_diffusion_models_for_export

    logger.info("Decomposing diffusion pipeline: %s", type(pipeline).__name__)
    models_and_configs = get_diffusion_models_for_export(
        pipeline,
        int_dtype=int_dtype,
        float_dtype=float_dtype,
        exporter=exporter,
    )
    logger.info("Diffusion components: %s", list(models_and_configs.keys()))
    return models_and_configs


def decompose_model(
    model: Any,
    export_config: Any,
    library_name: str = "transformers",
    exporter: str = "onnx",
    int_dtype: str = "int64",
    float_dtype: str = "fp32",
) -> Optional[Dict[str, Tuple[Any, Any]]]:
    """Automatically decompose a model into exportable submodels.

    Detects the model type and applies the appropriate decomposition
    strategy. Single-component models return None (no decomposition needed).

    Args:
        model: The pretrained model or pipeline.
        export_config: The base ExporterConfig.
        library_name: The model library ("transformers" or "diffusers").
        exporter: Export backend name.
        int_dtype: Integer dtype for diffusion exports.
        float_dtype: Float dtype for diffusion exports.

    Returns:
        Dictionary of submodel components if decomposition is needed,
        or None for single-component models.
    """
    if library_name == "diffusers":
        return get_diffusion_models(
            pipeline=model,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            exporter=exporter,
        )

    # Check if model is encoder-decoder
    if hasattr(model.config, "is_encoder_decoder") and model.config.is_encoder_decoder:
        return get_encoder_decoder_models(model, export_config)

    # Check for decoder-only models with past key-values support
    if hasattr(export_config, "use_past") and export_config.use_past:
        return get_decoder_models(model, export_config)

    logger.info("Model does not require decomposition")
    return None
