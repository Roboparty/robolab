# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""MDP terms for RP1 24-DoF SMP locomotion: commands, observations, rewards, symmetry."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import CommandTerm, CommandTermCfg, ManagerTermBase, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from tensordict import TensorDict

from robolab.assets.robots.roboparty import RP1_24DOF_BODY_ORDER, RP1_24DOF_JOINT_ORDER
from robolab.tasks.direct.base.mdp.symmetry.rp1 import mirror_joints

from .gsi import classify_motion_conditions, condition_matched_gsi_reset

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

RP1_NUM_JOINTS = len(RP1_24DOF_JOINT_ORDER)
RP1_ACTOR_FRAME_DIM = 9 + 3 * RP1_NUM_JOINTS  # 81
RP1_CRITIC_FRAME_DIM = RP1_ACTOR_FRAME_DIM + 3  # 84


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


# ---------------------------------------------------------------------------
# Oldest-first 10-frame frame-major proprioceptive history seeded from GSI
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Penalty-gated multiplicative SMP reward (task * penalty_gate * floored_smp)
# ---------------------------------------------------------------------------


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def _self_collision_count(env: ManagerBasedRLEnv, sensor_name: str, force_threshold: float) -> torch.Tensor:
    data = env.scene.sensors[sensor_name].data
    if data.normal_force_matrix_w_history is not None:
        normal = _as_torch(data.net_normal_forces_w_history)[:, :3]
        ground = _as_torch(data.normal_force_matrix_w_history)[:, :3]
    else:
        bodies = [env.scene.sensors["self_contact_" + b].data for b in RP1_24DOF_BODY_ORDER]
        normal = torch.cat([_as_torch(b.net_normal_forces_w_history)[:, :3] for b in bodies], dim=2)
        ground = torch.cat([_as_torch(b.normal_force_matrix_w_history)[:, :3] for b in bodies], dim=2)
    residual = normal - ground.sum(dim=3)
    return (residual.norm(dim=-1) > force_threshold).any(dim=1).float().sum(dim=1)


def smp_locomotion_reward(
    env: ManagerBasedRLEnv,
    command_name: str = "twist",
    sensor_name: str = "contact_forces",
    torso_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=["waist_yaw_link"]),
    foot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    ),
    foot_sensor_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
    ),
    fixed_timesteps: tuple[int, ...] = (8, 15, 22),
    ws: float = 9.0,
    penalty_gate_floor: float = 0.2,
    smp_reward_floor: float = 0.1,
    action_rate_alpha: float = 0.08,
    torso_gravity_alpha: float = 2.5,
    torso_ang_vel_alpha: float = 0.25,
    dof_vel_alpha: float = 1.0e-3,
    dof_acc_alpha: float = 5.0e-7,
    dof_torque_alpha: float = 2.5e-6,
    dof_torque_rate_alpha: float = 2.5e-5,
    feet_slide_alpha: float = 0.25,
    self_collision_alpha: float = 0.1,
    self_collision_force_threshold: float = 10.0,
    target_pos_limit_alpha: float = 5.0,
    dof_pos_limit_alpha: float = 1.0,
    soft_limit_factor: float = 0.95,
) -> torch.Tensor:
    """Compute ``task * penalty_gate * floored_smp`` with 3-condition diffusion prior guidance."""
    robot = env.scene["robot"]
    command = env.command_manager.get_command(command_name)

    # 1. Task reward: omnidirectional body-frame twist tracking with progress gates.
    lin_vel_b = robot.data.root_lin_vel_b.torch
    ang_vel_b = robot.data.root_ang_vel_b.torch
    target_xy, target_yaw = command[:, :2], command[:, 2]
    actual_xy, actual_yaw = lin_vel_b[:, :2], ang_vel_b[:, 2]

    target_xy_sq = torch.sum(torch.square(target_xy), dim=-1)
    tracking = torch.exp(
        -torch.sum(torch.square(actual_xy - target_xy), dim=-1) - torch.square(actual_yaw - target_yaw) / (3.14**2)
    )
    lin_prog = (torch.sum(actual_xy * target_xy, dim=-1) / target_xy_sq.clamp_min(1.0e-8)).clamp(0.0, 1.0)
    lin_gate = torch.where(torch.sqrt(target_xy_sq) >= 0.1, lin_prog, torch.ones_like(lin_prog))
    yaw_prog = (actual_yaw * target_yaw / torch.square(target_yaw).clamp_min(1.0e-8)).clamp(0.0, 1.0)
    yaw_gate = torch.where(target_yaw.abs() >= 0.1, yaw_prog, torch.ones_like(yaw_prog))
    task = tracking * lin_gate * yaw_gate

    # 2. Regularization penalties folded into a bounded multiplicative gate.
    torso_id = torso_cfg.body_ids[0]
    torso_quat_w = robot.data.body_link_quat_w.torch[:, torso_id]
    grav_w = torch.zeros(env.num_envs, 3, device=env.device, dtype=torso_quat_w.dtype)
    grav_w[:, 2] = -1.0
    torso_grav_b = math_utils.quat_apply_inverse(torso_quat_w, grav_w)
    torso_ang_b = math_utils.quat_apply_inverse(torso_quat_w, robot.data.body_link_ang_vel_w.torch[:, torso_id])

    torque = robot.data.applied_torque.torch
    last_torque = getattr(env, "_smp_last_torque", None)
    if not isinstance(last_torque, torch.Tensor) or last_torque.shape != torque.shape:
        last_torque = torque.detach().clone()
    else:
        new_ep = env.episode_length_buf <= 1
        if new_ep.any():
            last_torque = last_torque.clone()
            last_torque[new_ep] = torque[new_ep].detach()
    torque_rate_l2 = torch.sum(torch.square(last_torque - torque), dim=-1)
    env._smp_last_torque = torque.detach().clone()

    foot_forces = env.scene.sensors[sensor_name].data.net_normal_forces_w_history.torch[:, :3, foot_sensor_cfg.body_ids]
    foot_contact = foot_forces.norm(dim=-1).amax(dim=1) > 1.0
    foot_slip = (robot.data.body_link_lin_vel_w.torch[:, foot_cfg.body_ids, :2].norm(dim=-1) * foot_contact).sum(dim=1)
    foot_slip = foot_slip * (torch.linalg.vector_norm(target_xy, dim=-1) >= 0.2)

    limits = robot.data.joint_pos_limits.torch
    q_target = env.action_manager.get_term("joint_pos").processed_actions
    if hasattr(q_target, "torch"):
        q_target = q_target.torch
    target_viol = (limits[..., 0] - q_target).clamp_min(0.0) + (q_target - limits[..., 1]).clamp_min(0.0)
    target_limit_pen = torch.sum(target_viol + torch.square(target_viol), dim=-1)

    mid = 0.5 * (limits[..., 0] + limits[..., 1])
    half_span = 0.5 * (limits[..., 1] - limits[..., 0]) * soft_limit_factor
    q_pos = robot.data.joint_pos.torch
    dof_limit_viol = ((mid - half_span) - q_pos).clamp_min(0.0) + (q_pos - (mid + half_span)).clamp_min(0.0)
    dof_limit_pen = torch.sum(dof_limit_viol, dim=-1)

    penalty = (
        action_rate_alpha * isaac_mdp.action_rate_l2(env)
        + torso_gravity_alpha * torch.sum(torch.square(torso_grav_b[:, :2]), dim=-1)
        + torso_ang_vel_alpha * torch.sum(torch.square(torso_ang_b[:, :2]), dim=-1)
        + dof_vel_alpha * torch.sum(torch.square(robot.data.joint_vel.torch), dim=-1)
        + dof_acc_alpha * torch.sum(torch.square(robot.data.joint_acc.torch), dim=-1)
        + dof_torque_alpha * torch.sum(torch.square(torque), dim=-1)
        + dof_torque_rate_alpha * torque_rate_l2
        + feet_slide_alpha * foot_slip
        + self_collision_alpha * _self_collision_count(env, sensor_name, self_collision_force_threshold)
        + target_pos_limit_alpha * target_limit_pen
        + dof_pos_limit_alpha * dof_limit_pen
    )
    penalty_gate = penalty_gate_floor + (1.0 - penalty_gate_floor) * torch.exp(-penalty)

    # 3. 3-condition SDS diffusion prior reward.
    origins = env.scene.env_origins
    env._smp_buffer.update(
        robot.data.root_pos_w.torch - origins,
        robot.data.root_quat_w.torch,
        robot.data.root_lin_vel_w.torch,
        robot.data.root_ang_vel_w.torch,
        robot.data.body_pos_w.torch[:, env._smp_ee_ids] - origins[:, None, :],
        robot.data.joint_pos.torch,
        robot.data.joint_vel.torch,
    )
    model, scheduler, q_low, q_high, _, _ = env._smp_bundle
    x_0 = 2.0 * (env._smp_buffer.compute_features() - q_low) / (q_high - q_low + 1e-8) - 1.0
    cond_ids = classify_motion_conditions(command)

    total_err = torch.zeros(env.num_envs, device=env.device)
    with torch.no_grad():
        for t_scalar in fixed_timesteps:
            t = torch.full((env.num_envs,), t_scalar, dtype=torch.long, device=env.device)
            noise = torch.randn_like(x_0)
            eps_hat = model(scheduler.add_noise(x_0, noise, t), t, cond_ids)
            mse = torch.square(eps_hat - noise).mean(dim=(-1, -2))
            total_err += env._smp_normalizer.update_and_normalize(t_scalar, mse, cond_ids)
    prior = torch.exp(-(total_err / len(fixed_timesteps)) * ws)
    floored_prior = smp_reward_floor + (1.0 - smp_reward_floor) * prior

    # Lightweight per-step diagnostics for TensorBoard / W&B.
    log = env.extras.setdefault("log", {})
    log["SMP/task_reward"] = task.mean()
    log["SMP/prior_reward"] = prior.mean()
    log["SMP/penalty_gate"] = penalty_gate.mean()
    log["SMP/torso_tilt_deg"] = (torch.acos((-torso_grav_b[:, 2]).clamp(-1.0, 1.0)) * (180.0 / 3.14159265)).mean()
    log["SMP/target_limit_viol"] = target_viol.sum(dim=-1).mean()
    log["SMP/dof_limit_viol"] = dof_limit_viol.sum(dim=-1).mean()
    lat_mask = (cond_ids == 1) | (cond_ids == 2)
    if lat_mask.any():
        log["SMP/lat_prior_reward"] = prior[lat_mask].mean()
        log["SMP/lat_task_reward"] = task[lat_mask].mean()

    return task * penalty_gate * floored_prior


# ---------------------------------------------------------------------------
# Left-right sagittal symmetry augmentation for 10-frame frame-major obs
# ---------------------------------------------------------------------------


def mirror_smp_observations(values: torch.Tensor, *, critic: bool = False) -> torch.Tensor:
    frame_dim = RP1_CRITIC_FRAME_DIM if critic else RP1_ACTOR_FRAME_DIM
    history_len, rem = divmod(values.shape[-1], frame_dim)
    if history_len == 0 or rem != 0:
        raise ValueError(f"Expected multiple of {frame_dim}, got {values.shape[-1]}.")
    frames = values.reshape(*values.shape[:-1], history_len, frame_dim)
    out = frames.clone()
    offset = 3 if critic else 0
    if critic:
        out[..., :3] *= out.new_tensor((1, -1, 1))
    out[..., offset : offset + 3] *= out.new_tensor((-1, 1, -1))
    out[..., offset + 3 : offset + 6] *= out.new_tensor((1, -1, 1))
    for start in (offset + 6, offset + 30, offset + 54):
        out[..., start : start + RP1_NUM_JOINTS] = mirror_joints(
            frames[..., start : start + RP1_NUM_JOINTS], RP1_24DOF_JOINT_ORDER
        )
    out[..., -3:] *= out.new_tensor((1, -1, -1))
    return out.flatten(-2)


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Augment RP1 SMP observations and actions with sagittal left-right symmetry."""
    del env
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        mirrored["policy"] = mirror_smp_observations(obs["policy"], critic=False)
        mirrored["critic"] = mirror_smp_observations(obs["critic"], critic=True)
        obs_aug = torch.cat((obs, mirrored), dim=0)

    actions_aug = (
        None if actions is None else torch.cat((actions, mirror_joints(actions, RP1_24DOF_JOINT_ORDER)), dim=0)
    )
    return obs_aug, actions_aug
