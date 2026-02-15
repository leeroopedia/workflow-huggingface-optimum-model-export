"""Export configuration construction module.

Retrieves and constructs backend-specific export configurations that define
input/output tensor specs, dynamic axes, and validation tolerances.
"""

from .constructor import build_export_config, get_config_constructor
