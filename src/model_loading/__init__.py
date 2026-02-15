"""Model loading and preparation module.

Loads pretrained models from the HuggingFace Hub or local directories,
detects the framework, and prepares the model for export.
"""

from .loader import load_model, determine_framework
