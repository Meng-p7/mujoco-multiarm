"""Sequential scripted expert for the heterogeneous handoff task."""

from __future__ import annotations

import numpy as np

from .pick_place import PickPlaceExpert


class HandoffExpert:
    """Use each arm's unified pick-and-place controller in sequence."""

    def __init__(self, env, robot_names: tuple[str, str] | None = None) -> None:
        if len(env.robots) != 2:
            raise ValueError("handoff requires exactly two robots")
        names = tuple(env.robots) if robot_names is None else robot_names
        if len(names) != 2 or any(name not in env.robots for name in names):
            raise ValueError("handoff robot_names must name both environment robots")
        self.env = env
        self.names = names
        self._stage = 0
        self._steps = 0
        self.last_status = "ok"

    def reset(self) -> None:
        self._stage = 0
        self._steps = 0
        self.last_status = "ok"
        handoff = self.env.data.xpos[self.env.task.handoff_body_id]
        retreat = handoff + np.array([0.0, 0.24, 0.20])
        self._giver = PickPlaceExpert(
            self.env,
            self.names[0],
            target_pos=tuple(handoff),
            retreat_pos=tuple(retreat),
        )
        self._receiver = PickPlaceExpert(
            self.env,
            self.names[1],
            target_pos=tuple(self.env.data.xpos[self.env.task.target_body_id]),
            position_only=True,
        )
        self._giver.reset()
        self._receiver.reset()

    def predict(self, step_idx: int) -> np.ndarray:
        if step_idx == 0:
            self.reset()
        action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        for name in self.names:
            command_mode = self.env.robots[name].spec.gripper.command_mode
            action[self.env.action_slice(name)][-1] = (
                1.0 if command_mode == "absolute" else 0.0
            )
        if self._stage == 0:
            local = self._giver.predict(self._steps)
            action[self.env.action_slice(self.names[0])] = local
            if self._giver._phase >= len(self._giver.PHASE_NAMES) - 1:
                self._stage = 1
                self._steps = 0
                self._receiver.reset()
            else:
                self._steps += 1
        else:
            local = self._receiver.predict(self._steps)
            action[self.env.action_slice(self.names[1])] = local
            self._steps += 1
            self.last_status = self._receiver.last_status
        return action
