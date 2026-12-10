"""Built-in manipulation tasks."""

from .base import ManipulationTask, TaskResult
from .peg_in_hole import PegInHoleTask
from .pick_place import PickPlaceTask

__all__ = ["ManipulationTask", "PegInHoleTask", "PickPlaceTask", "TaskResult"]
