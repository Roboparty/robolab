# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""SMP reward terms and penalty helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg

from robolab.assets.robots.roboparty import RP1_24DOF_BODY_ORDER

from ..gsi import classify_motion_conditions

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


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
