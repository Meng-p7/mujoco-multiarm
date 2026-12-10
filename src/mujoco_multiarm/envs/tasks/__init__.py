"""Built-in manipulation tasks."""

from .base import ManipulationTask, TaskResult
from .handoff import HandoffTask
from .peg_in_hole import PegInHoleTask
from .pick_place import PickPlaceTask

__all__ = [
    "HandoffTask",
    "ManipulationTask",
    "PegInHoleTask",
    "PickPlaceTask",
    "TaskResult",
]
