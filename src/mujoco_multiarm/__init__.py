"""Modular multi-arm MuJoCo manipulation platform."""

from .envs import BaseManipulationEnv
from .robots import RobotSpec, load_robot_spec

__all__ = ["BaseManipulationEnv", "RobotSpec", "load_robot_spec"]
__version__ = "0.1.0"
