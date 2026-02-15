"""Model decomposition module.

Decomposes multi-component models (encoder-decoder, diffusion pipelines)
into individually exportable submodels, each with its own export configuration.
"""

from .splitter import (
    decompose_model,
    get_encoder_decoder_models,
    get_decoder_models,
    get_diffusion_models,
)
