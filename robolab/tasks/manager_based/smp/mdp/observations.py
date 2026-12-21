# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Frame-major proprioceptive history observations for RP1 SMP."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.managers import ManagerTermBase, ObservationTermCfg

from robolab.assets.robots.roboparty import RP1_24DOF_JOINT_ORDER

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

RP1_NUM_JOINTS = len(RP1_24DOF_JOINT_ORDER)
RP1_ACTOR_FRAME_DIM = 9 + 3 * RP1_NUM_JOINTS  # 81
RP1_CRITIC_FRAME_DIM = RP1_ACTOR_FRAME_DIM + 3  # 84


class RP1SmpHistoryObs(ManagerTermBase):
    """10-frame oldest-first frame-major history (81-D policy / 84-D critic) with 9-frame GSI prefix."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._history_length = int(cfg.params.get("history_length", 10))
        self._command_name = str(cfg.params.get("command_name", "twist"))
        self._include_base_lin_vel = bool(cfg.params.get("include_base_lin_vel", False))
        self._add_noise = bool(cfg.params.get("add_noise", False))

        self._frame_dim = RP1_CRITIC_FRAME_DIM if self._include_base_lin_vel else RP1_ACTOR_FRAME_DIM
        self._buffer = torch.zeros(self._history_length, env.num_envs, self._frame_dim, device=env.device)
        self._pointer = -1
        self._pending_reset = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

        noise_bounds = (0.2,) * 3 + (0.05,) * 3 + (0.01,) * RP1_NUM_JOINTS + (0.5,) * RP1_NUM_JOINTS + (0.0,) * (RP1_NUM_JOINTS + 3)
        if self._include_base_lin_vel:
            noise_bounds = (0.0,) * 3 + noise_bounds
        self._noise_bounds = torch.tensor(noise_bounds, dtype=torch.float32, device=env.device)

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> None:
        if env_ids is None or isinstance(env_ids, slice):
            self._pending_reset[:] = True
        else:
            self._pending_reset[torch.as_tensor(env_ids, dtype=torch.long, device=self.device)] = True

    def _apply_noise(self, frames: torch.Tensor) -> torch.Tensor:
        if not self._add_noise:
            return frames
        return frames + torch.empty_like(frames).uniform_(-1.0, 1.0) * self._noise_bounds

    def _current_frame(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        robot = env.scene["robot"]
        actor = torch.cat(
            (
                robot.data.root_ang_vel_b.torch,
                robot.data.projected_gravity_b.torch,
                robot.data.joint_pos.torch - robot.data.default_joint_pos.torch,
                robot.data.joint_vel.torch - robot.data.default_joint_vel.torch,
                env.action_manager.action,
                env.command_manager.get_command(self._command_name),
            ),
            dim=-1,
        )
        if self._include_base_lin_vel:
            return torch.cat((robot.data.root_lin_vel_b.torch, actor), dim=-1)
        return actor

    def _gsi_prefix(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, prefix_len: int) -> torch.Tensor:
        buf = env._smp_buffer
        start, stop = buf.window_size - prefix_len - 1, buf.window_size - 1
        q_w = buf.root_quat_w[env_ids, start:stop]
        v_w = buf.root_lin_vel_w[env_ids, start:stop]
        w_w = buf.root_ang_vel_w[env_ids, start:stop]
        jpos = buf.joint_pos[env_ids, start:stop]
        jvel = buf.joint_vel[env_ids, start:stop]
        n = int(env_ids.numel())

        q_flat = q_w.reshape(-1, 4)
        grav_w = torch.zeros(n * prefix_len, 3, device=env.device, dtype=q_w.dtype)
        grav_w[:, 2] = -1.0
        ang_vel_b = math_utils.quat_apply_inverse(q_flat, w_w.reshape(-1, 3)).reshape(n, prefix_len, 3)
        proj_grav = math_utils.quat_apply_inverse(q_flat, grav_w).reshape(n, prefix_len, 3)

        robot = env.scene["robot"]
        jpos_rel = jpos - robot.data.default_joint_pos.torch[env_ids, None, :]
        jvel_rel = jvel - robot.data.default_joint_vel.torch[env_ids, None, :]

        act_term = env.action_manager.get_term("joint_pos")
        scale = act_term._scale[env_ids, None, :] if isinstance(act_term._scale, torch.Tensor) else act_term._scale
        offset = act_term._offset[env_ids, None, :] if isinstance(act_term._offset, torch.Tensor) else act_term._offset
        action = (jpos - offset) / scale
        cmd = env.command_manager.get_command(self._command_name)[env_ids, None, :].expand(-1, prefix_len, -1)

        actor = torch.cat((ang_vel_b, proj_grav, jpos_rel, jvel_rel, action, cmd), dim=-1)
        if self._include_base_lin_vel:
            lin_vel_b = math_utils.quat_apply_inverse(q_flat, v_w.reshape(-1, 3)).reshape(n, prefix_len, 3)
            return torch.cat((lin_vel_b, actor), dim=-1)
        return actor

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str = "twist",
        history_length: int = 10,
        include_base_lin_vel: bool = False,
        add_noise: bool = False,
    ) -> torch.Tensor:
        del command_name, history_length, include_base_lin_vel, add_noise
        current = self._apply_noise(self._current_frame(env))
        next_ptr = (self._pointer + 1) % self._history_length
        reset_ids = torch.nonzero(self._pending_reset, as_tuple=False).flatten()
        if reset_ids.numel() > 0:
            prefix_len = self._history_length - 1
            if prefix_len > 0:
                if hasattr(env, "_smp_buffer"):
                    prefix = self._apply_noise(self._gsi_prefix(env, reset_ids, prefix_len))
                else:
                    prefix = current[reset_ids, None, :].expand(-1, prefix_len, -1)
                slots = (torch.arange(prefix_len, device=env.device) + next_ptr + 1) % self._history_length
                self._buffer[slots[:, None], reset_ids[None, :]] = prefix.transpose(0, 1)
            self._pending_reset[reset_ids] = False

        self._buffer[next_ptr] = current
        self._pointer = next_ptr
        order = (torch.arange(self._history_length, device=env.device) + self._pointer + 1) % self._history_length
        return self._buffer.index_select(0, order).transpose(0, 1).reshape(env.num_envs, -1)
