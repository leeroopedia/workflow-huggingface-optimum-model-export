"""Dummy input generation module.

Generates architecture-specific dummy inputs for model tracing during
export. Supports text, vision, audio, and multimodal input types.
"""

from .generator import generate_dummy_inputs, DEFAULT_SHAPES
