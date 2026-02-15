"""Task and model resolution module.

Resolves the ML task for a given model and retrieves the appropriate
model loader class via the Optimum TasksManager registry.
"""

from .resolver import resolve_task, resolve_model_class, get_supported_tasks
