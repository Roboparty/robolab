# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Command terms for RP1 SMP locomotion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

from ..gsi import condition_matched_gsi_reset

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _to_env_ids(env_ids: Sequence[int] | slice | None, num_envs: int, device: torch.device) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(num_envs, dtype=torch.long, device=device)
    return torch.as_tensor(env_ids, dtype=torch.long, device=device)


# ---------------------------------------------------------------------------
# Omnidirectional twist command + 3-cond matched GSI reset
# ---------------------------------------------------------------------------


class RP1SmpTwistCommand(CommandTerm):
    """50% scaled omni + 50% directional (1:1:1:1) twist sampler with 36k-step speed curriculum."""

    cfg: RP1SmpTwistCommandCfg

    def __init__(self, cfg: RP1SmpTwistCommandCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        ids = _to_env_ids(env_ids, self.num_envs, self.device)
        n = int(ids.numel())
        if n == 0:
            return
        if self.cfg.fixed_command is not None:
            self.vel_command_b[ids] = self.vel_command_b.new_tensor(self.cfg.fixed_command)
            return
        self.vel_command_b[ids] = 0.0

        cur_step = int(getattr(self._env, "common_step_counter", 0))
        late = self.cfg.late_command_after_env_steps > 0 and cur_step >= self.cfg.late_command_after_env_steps

        omni = torch.rand(n, device=self.device) < self.cfg.omnidirectional_ratio
        if omni.any():
            omni_ids = ids[omni]
            c = int(omni.sum().item())
            scale = torch.rand(c, 1, device=self.device)
            cmd = torch.empty(c, 3, device=self.device)
            cmd[:, 0].uniform_(*self.cfg.lin_vel_x)
            cmd[:, 1].uniform_(*self.cfg.lin_vel_y)
            cmd[:, 2].uniform_(*self.cfg.ang_vel_z)
            self.vel_command_b[omni_ids] = cmd * scale

        rem_ids = ids[~omni]
        m = int(rem_ids.numel())
        if m == 0:
            return

        fwd_rng = self.cfg.late_forward_speed_range if late else self.cfg.forward_speed_range
        bwd_rng = self.cfg.late_backward_speed_range if late else self.cfg.backward_speed_range
        lat_rng = self.cfg.late_lateral_speed_range if late else self.cfg.lateral_speed_range
        trn_rng = self.cfg.turn_ang_vel_z_abs_range

        mode = torch.randint(0, 4, (m,), device=self.device)
        fwd, bwd, lat, trn = mode == 0, mode == 1, mode == 2, mode == 3
        if fwd.any():
            sub = rem_ids[fwd]
            self.vel_command_b[sub, 0] = torch.empty(sub.numel(), device=self.device).uniform_(*fwd_rng)
        if bwd.any():
            sub = rem_ids[bwd]
            self.vel_command_b[sub, 0] = -torch.empty(sub.numel(), device=self.device).uniform_(*bwd_rng)
        if lat.any():
            sub = rem_ids[lat]
            spd = torch.empty(sub.numel(), device=self.device).uniform_(*lat_rng)
            sgn = torch.where(torch.rand(sub.numel(), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[sub, 1] = sgn * spd
        if trn.any():
            sub = rem_ids[trn]
            spd = torch.empty(sub.numel(), device=self.device).uniform_(*trn_rng)
            sgn = torch.where(torch.rand(sub.numel(), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[sub, 2] = sgn * spd

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, float]:
        extras = super().reset(env_ids)
        if not self.cfg.use_gsi_reset or not hasattr(self._env, "_smp_gsi_pool"):
            return extras
        ids = _to_env_ids(env_ids, self.num_envs, self.device)
        condition_matched_gsi_reset(self._env, ids, self.vel_command_b, top_k=self.cfg.gsi_top_k)
        return extras


@configclass
class RP1SmpTwistCommandCfg(CommandTermCfg):
    """Configuration for RP1 SMP omnidirectional twist commands with matched GSI reset."""

    class_type: type = RP1SmpTwistCommand
    resampling_time_range: tuple[float, float] = (3.0, 8.0)
    omnidirectional_ratio: float = 0.5
    lin_vel_x: tuple[float, float] = (-1.2, 1.2)
    lin_vel_y: tuple[float, float] = (-0.6, 0.6)
    ang_vel_z: tuple[float, float] = (-1.57, 1.57)

    forward_speed_range: tuple[float, float] = (0.75, 1.15)
    backward_speed_range: tuple[float, float] = (0.60, 1.00)
    lateral_speed_range: tuple[float, float] = (0.22, 0.42)
    turn_ang_vel_z_abs_range: tuple[float, float] = (1.5, 2.2)

    late_command_after_env_steps: int = 36_000
    late_forward_speed_range: tuple[float, float] = (0.20, 1.15)
    late_backward_speed_range: tuple[float, float] = (0.20, 1.00)
    late_lateral_speed_range: tuple[float, float] = (0.20, 0.42)

    use_gsi_reset: bool = True
    gsi_top_k: int = 64
    fixed_command: tuple[float, float, float] | None = None
