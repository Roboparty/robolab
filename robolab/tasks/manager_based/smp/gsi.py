# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Motion feature buffer, 3-condition classifier, and Generative State Initialization (GSI)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch

from robolab.assets.robots.roboparty import RP1_24DOF_JOINT_ORDER
from robolab.tasks.direct.base.mdp.symmetry.rp1 import mirror_joints

from .prior import (
    RP1_SMP_CONDITIONS,
    RP1_SMP_EE_BODY_NAMES,
    RP1_SMP_FEATURE_DIM,
    GlobalSharedDiffNormalizer,
    load_denoiser,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GSI_MATCH_CHUNK_SIZE = 512


# ---------------------------------------------------------------------------
# Kinematics helpers (Isaac Lab 3 xyzw quaternion convention)
# ---------------------------------------------------------------------------


def rot6d_to_quat(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D tan-norm ``[col0, col2]`` to an ``xyzw`` quaternion."""
    col0 = torch.nn.functional.normalize(d6[..., :3], dim=-1)
    col2 = d6[..., 3:6] - (col0 * d6[..., 3:6]).sum(dim=-1, keepdim=True) * col0
    col2 = torch.nn.functional.normalize(col2, dim=-1)
    col1 = torch.cross(col2, col0, dim=-1)
    return math_utils.quat_from_matrix(torch.stack([col0, col1, col2], dim=-1))


def mirror_features(windows: torch.Tensor) -> torch.Tensor:
    """Sagittal left-right reflection of 54-D RP1 SMP feature windows."""
    if windows.shape[-1] != RP1_SMP_FEATURE_DIM:
        raise ValueError(f"Expected {RP1_SMP_FEATURE_DIM} features, got {windows.shape[-1]}.")
    out = windows.clone()
    out[..., :3] *= out.new_tensor((1, -1, 1))
    out[..., 3:9] *= out.new_tensor((1, -1, 1, 1, -1, 1))
    out[..., 9:33] = mirror_joints(windows[..., 9:33], RP1_24DOF_JOINT_ORDER)
    ee = windows[..., 33:48].reshape(*windows.shape[:-1], 5, 3)
    out[..., 33:48] = (ee[..., [1, 0, 2, 4, 3], :] * out.new_tensor((1, -1, 1))).flatten(-2)
    out[..., 48:51] *= out.new_tensor((1, -1, 1))
    out[..., 51:54] *= out.new_tensor((-1, 1, -1))
    return out


def classify_motion_conditions(
    command: torch.Tensor,
    lateral_vy_min: float = 0.15,
    lateral_ratio_min: float = 1.5,
    lateral_yaw_max: float = 0.5,
) -> torch.Tensor:
    """Classify twist commands ``[vx, vy, wz]`` into (0=regular, 1=lateral_left, 2=lateral_right)."""
    vx, vy, wz = command[:, 0], command[:, 1], command[:, 2]
    is_lat = (
        (vy.abs() >= lateral_vy_min)
        & (vy.abs() >= lateral_ratio_min * vx.abs())
        & (wz.abs() <= lateral_yaw_max)
    )
    cond_ids = torch.zeros(command.shape[0], dtype=torch.long, device=command.device)
    cond_ids = torch.where(is_lat & (vy > 0.0), torch.ones_like(cond_ids), cond_ids)
    return torch.where(is_lat & (vy < 0.0), torch.full_like(cond_ids, 2), cond_ids)


# ---------------------------------------------------------------------------
# Rolling 20-frame motion feature buffer
# ---------------------------------------------------------------------------


class MotionFeatureBuffer:
    """Rolling per-env kinematic buffer anchored at the last frame's yaw-only local frame."""

    def __init__(self, num_envs: int, window_size: int, num_joints: int, num_ee: int, device: torch.device | str):
        self.num_envs = num_envs
        self.window_size = window_size
        self.num_joints = num_joints
        self.num_ee = num_ee
        self.device = torch.device(device)

        self.root_pos_w = torch.zeros(num_envs, window_size, 3, device=self.device)
        self.root_quat_w = torch.zeros(num_envs, window_size, 4, device=self.device)
        self.root_quat_w[..., 3] = 1.0  # xyzw identity
        self.root_lin_vel_w = torch.zeros(num_envs, window_size, 3, device=self.device)
        self.root_ang_vel_w = torch.zeros(num_envs, window_size, 3, device=self.device)
        self.ee_pos_w = torch.zeros(num_envs, window_size, num_ee, 3, device=self.device)
        self.joint_pos = torch.zeros(num_envs, window_size, num_joints, device=self.device)
        self.joint_vel = torch.zeros(num_envs, window_size, num_joints, device=self.device)

    def reset(
        self,
        env_ids: torch.Tensor,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        root_lin_vel_w: torch.Tensor,
        root_ang_vel_w: torch.Tensor,
        ee_pos_w: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> None:
        if env_ids.numel() == 0:
            return
        self.root_pos_w[env_ids] = root_pos_w
        self.root_quat_w[env_ids] = root_quat_w
        self.root_lin_vel_w[env_ids] = root_lin_vel_w
        self.root_ang_vel_w[env_ids] = root_ang_vel_w
        self.ee_pos_w[env_ids] = ee_pos_w
        self.joint_pos[env_ids] = joint_pos
        self.joint_vel[env_ids] = joint_vel

    def update(
        self,
        root_pos_w: torch.Tensor,
        root_quat_w: torch.Tensor,
        root_lin_vel_w: torch.Tensor,
        root_ang_vel_w: torch.Tensor,
        ee_pos_w: torch.Tensor,
        joint_pos: torch.Tensor,
        joint_vel: torch.Tensor,
    ) -> None:
        for attr, val in (
            ("root_pos_w", root_pos_w),
            ("root_quat_w", root_quat_w),
            ("root_lin_vel_w", root_lin_vel_w),
            ("root_ang_vel_w", root_ang_vel_w),
            ("ee_pos_w", ee_pos_w),
            ("joint_pos", joint_pos),
            ("joint_vel", joint_vel),
        ):
            buf = torch.roll(getattr(self, attr), shifts=-1, dims=1)
            buf[:, -1] = val
            setattr(self, attr, buf)

    def compute_features(self) -> torch.Tensor:
        """Return ``(num_envs, W, 54)`` features in the last frame's heading-aligned frame."""
        n, w, e = self.num_envs, self.window_size, self.num_ee
        anchor_pos = self.root_pos_w[:, -1]
        yaw_t = math_utils.yaw_quat(self.root_quat_w[:, -1])
        heading_inv = math_utils.quat_conjugate(yaw_t)[:, None, :].expand(n, w, 4).reshape(-1, 4)
        yaw_w = yaw_t[:, None, :].expand(n, w, 4).reshape(-1, 4)

        root_pos_local = math_utils.quat_apply_inverse(
            yaw_w, (self.root_pos_w - anchor_pos[:, None, :]).reshape(-1, 3)
        ).reshape(n, w, 3).clone()
        root_pos_local[..., 2] = self.root_pos_w[..., 2]

        rot_local = math_utils.quat_mul(heading_inv, self.root_quat_w.reshape(-1, 4))
        rot_mat = math_utils.matrix_from_quat(rot_local).reshape(n, w, 3, 3)
        root_rot_6d = torch.cat([rot_mat[..., :, 0], rot_mat[..., :, 2]], dim=-1)

        yaw_e = yaw_t[:, None, None, :].expand(n, w, e, 4).reshape(-1, 4)
        ee_local = math_utils.quat_apply_inverse(
            yaw_e, (self.ee_pos_w - self.root_pos_w[:, :, None, :]).reshape(-1, 3)
        ).reshape(n, w, e * 3)

        lin_vel_local = math_utils.quat_apply_inverse(yaw_w, self.root_lin_vel_w.reshape(-1, 3)).reshape(n, w, 3)
        ang_vel_local = math_utils.quat_apply_inverse(yaw_w, self.root_ang_vel_w.reshape(-1, 3)).reshape(n, w, 3)
        return torch.cat([root_pos_local, root_rot_6d, self.joint_pos, ee_local, lin_vel_local, ang_vel_local], dim=-1)


# ---------------------------------------------------------------------------
# DDPM sampling, pool management, and condition-matched GSI reset
# ---------------------------------------------------------------------------


@torch.no_grad()
def _ddpm_sample(env: ManagerBasedRLEnv, n: int, condition_ids: torch.Tensor) -> torch.Tensor:
    model, scheduler, q_low, q_high, feature_dim, window_size = env._smp_bundle
    x_t = torch.randn(n, window_size, feature_dim, device=env.device)
    cids = condition_ids.to(device=env.device, dtype=torch.long)
    for t_int in reversed(range(scheduler.num_timesteps)):
        t = torch.full((n,), t_int, dtype=torch.long, device=env.device)
        x_t = scheduler.step(model(x_t, t, cids), x_t, t_int)
    return (x_t + 1.0) / 2.0 * (q_high - q_low) + q_low


def _refresh_pool_stats(env: ManagerBasedRLEnv) -> None:
    pool: torch.Tensor = env._smp_gsi_pool
    lin_vel = pool[..., 48:51]
    ang_vel = pool[..., 51:54]
    mean_vel_xy = lin_vel[..., :2].mean(dim=1)
    env._smp_gsi_stats = (
        mean_vel_xy,
        ang_vel[..., 2].mean(dim=1),
        torch.linalg.vector_norm(mean_vel_xy, dim=-1),
    )


@torch.no_grad()
def _reject_and_symmetrize_pool(env: ManagerBasedRLEnv, max_attempts: int = 8) -> None:
    pool: torch.Tensor = env._smp_gsi_pool
    conds: torch.Tensor = env._smp_gsi_pool_condition_ids
    half = len(pool) // 2
    primary = pool[:half]
    primary_conds = conds[:half]
    limits = env.scene["robot"].data.joint_pos_limits.torch[0].to(device=pool.device, dtype=pool.dtype)
    batch_size = int(env._smp_gsi_batch_size)

    for attempt in range(max_attempts + 1):
        q = primary[..., 9:33]
        invalid = ((q < limits[:, 0]) | (q > limits[:, 1])).any(dim=(1, 2))
        if not invalid.any():
            break
        if attempt == max_attempts:
            viol = torch.maximum((limits[:, 0] - q).clamp_min(0.0), (q - limits[:, 1]).clamp_min(0.0)).amax(dim=(1, 2))
            hard_bad = viol > 0.15
            if hard_bad.any():
                for c in range(len(RP1_SMP_CONDITIONS)):
                    bad_c = torch.nonzero(hard_bad & (primary_conds == c), as_tuple=False).flatten()
                    if bad_c.numel() == 0:
                        continue
                    good_c = torch.nonzero((~hard_bad) & (primary_conds == c), as_tuple=False).flatten()
                    if good_c.numel() == 0:
                        raise RuntimeError(
                            f"SMP prior produced no valid GSI windows for condition {c} "
                            f"(max_viol={viol[bad_c].max().item():.4f} rad)."
                        )
                    repl = good_c[torch.randint(0, good_c.numel(), (bad_c.numel(),), device=pool.device)]
                    primary[bad_c] = primary[repl]
            primary[..., 9:33] = primary[..., 9:33].clamp(min=limits[:, 0], max=limits[:, 1])
            break
        indexes = torch.nonzero(invalid, as_tuple=False).flatten()
        for start in range(0, len(indexes), batch_size):
            slots = indexes[start : start + batch_size]
            primary[slots] = _ddpm_sample(env, len(slots), primary_conds[slots])

    if half > 0:
        pool[half : 2 * half] = mirror_features(primary)
        swapped = primary_conds.clone()
        swapped[primary_conds == 1] = 2
        swapped[primary_conds == 2] = 1
        conds[half : 2 * half] = swapped
    _refresh_pool_stats(env)


@torch.no_grad()
def prime_sim_and_buffer(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    window: torch.Tensor,
) -> None:
    """Write the last window frame to sim and fill the 20-frame env-relative feature buffer."""
    n, w, _ = window.shape
    e = len(RP1_SMP_EE_BODY_NAMES)
    root_pos_local = window[..., 0:3]
    root_rot_6d = window[..., 3:9]
    joint_pos = window[..., 9:33]
    ee_pos_local = window[..., 33:48].reshape(n, w, e, 3)
    root_lin_vel_local = window[..., 48:51]
    root_ang_vel_local = window[..., 51:54]

    control_dt = float(env.step_dt)
    joint_vel = torch.zeros_like(joint_pos)
    if w > 1:
        joint_vel[:, 0] = (joint_pos[:, 1] - joint_pos[:, 0]) / control_dt
        joint_vel[:, 1:] = (joint_pos[:, 1:] - joint_pos[:, :-1]) / control_dt

    robot = env.scene["robot"]
    default_root = robot.data.default_root_state.torch[env_ids].clone()
    default_pos = default_root[:, 0:3]
    yaw_t = math_utils.yaw_quat(default_root[:, 3:7])
    yaw_w = yaw_t[:, None, :].expand(n, w, 4).reshape(-1, 4)

    local_xy = root_pos_local.clone()
    local_xy[..., 2] = 0.0
    pelvis_pos_w = math_utils.quat_apply(yaw_w, local_xy.reshape(-1, 3)).reshape(n, w, 3)
    pelvis_pos_w[..., 0] += default_pos[:, None, 0]
    pelvis_pos_w[..., 1] += default_pos[:, None, 1]
    pelvis_pos_w[..., 2] = root_pos_local[..., 2]

    rot_local_q = rot6d_to_quat(root_rot_6d.reshape(-1, 6))
    pelvis_quat_w = math_utils.quat_mul(yaw_w, rot_local_q).reshape(n, w, 4)
    lin_vel_w = math_utils.quat_apply(yaw_w, root_lin_vel_local.reshape(-1, 3)).reshape(n, w, 3)
    ang_vel_w = math_utils.quat_apply(yaw_w, root_ang_vel_local.reshape(-1, 3)).reshape(n, w, 3)

    yaw_e = yaw_t[:, None, None, :].expand(n, w, e, 4).reshape(-1, 4)
    ee_pos_w = math_utils.quat_apply(yaw_e, ee_pos_local.reshape(-1, 3)).reshape(n, w, e, 3) + pelvis_pos_w[:, :, None, :]

    origins = env.scene.env_origins[env_ids]
    last_root = torch.cat([pelvis_pos_w[:, -1] + origins, pelvis_quat_w[:, -1], lin_vel_w[:, -1], ang_vel_w[:, -1]], dim=-1)
    robot.write_root_state_to_sim(last_root, env_ids=env_ids)
    robot.write_joint_state_to_sim(joint_pos[:, -1], joint_vel[:, -1], env_ids=env_ids)
    env._smp_buffer.reset(env_ids, pelvis_pos_w, pelvis_quat_w, lin_vel_w, ang_vel_w, ee_pos_w, joint_pos, joint_vel)


def init_smp_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    ckpt_path: str,
    gsi_buffer_size: int = 4608,
    gsi_batch_size: int = 1024,
    compile_model: bool = True,
) -> None:
    """Startup event: load frozen 3-condition prior, allocate buffer/normalizer, build mirror-paired GSI pool."""
    del env_ids
    resolved = os.environ.get("SMP_PRIOR_CKPT") or ckpt_path
    if not resolved or not os.path.isfile(resolved):
        raise FileNotFoundError(
            f"SMP prior checkpoint not found: {resolved!r}. "
            "Run `python robolab/scripts/smp/pretrain.py` first or pass `SMP_PRIOR_CKPT=/path/to/prior.pt`."
        )

    robot = env.scene["robot"]
    model, scheduler, q_low, q_high, feature_dim, window_size = load_denoiser(
        resolved,
        env.device,
        expected_joint_names=tuple(robot.joint_names),
        expected_ee_names=RP1_SMP_EE_BODY_NAMES,
        expected_conditions=RP1_SMP_CONDITIONS,
    )
    if compile_model and torch.cuda.is_available():
        model = torch.compile(model, fullgraph=True)

    env._smp_bundle = (model, scheduler, q_low, q_high, feature_dim, window_size)
    env._smp_gsi_batch_size = int(gsi_batch_size)
    env._smp_gsi_head = 0
    env._smp_ee_ids = torch.tensor(
        robot.find_bodies(list(RP1_SMP_EE_BODY_NAMES), preserve_order=True)[0],
        dtype=torch.long,
        device=env.device,
    )
    env._smp_buffer = MotionFeatureBuffer(
        num_envs=env.num_envs,
        window_size=window_size,
        num_joints=len(robot.joint_names),
        num_ee=len(RP1_SMP_EE_BODY_NAMES),
        device=env.device,
    )
    env._smp_normalizer = GlobalSharedDiffNormalizer(num_timesteps=scheduler.num_timesteps, device=env.device)

    if gsi_buffer_size < 2 or gsi_buffer_size % 2 != 0:
        raise ValueError(f"gsi_buffer_size must be a positive even integer, got {gsi_buffer_size}.")
    half = gsi_buffer_size // 2
    pool_chunks, cond_chunks = [], []
    num_conds = len(RP1_SMP_CONDITIONS)
    for start in range(0, half, gsi_batch_size):
        bsz = min(gsi_batch_size, half - start)
        cids = torch.arange(start, start + bsz, device=env.device) % num_conds
        cond_chunks.append(cids)
        pool_chunks.append(_ddpm_sample(env, bsz, cids))
    primary_pool = torch.cat(pool_chunks, dim=0)
    primary_conds = torch.cat(cond_chunks, dim=0)
    env._smp_gsi_pool = torch.empty((gsi_buffer_size, window_size, feature_dim), device=env.device, dtype=primary_pool.dtype)
    env._smp_gsi_pool_condition_ids = torch.empty((gsi_buffer_size,), device=env.device, dtype=torch.long)
    env._smp_gsi_pool[:half] = primary_pool
    env._smp_gsi_pool_condition_ids[:half] = primary_conds
    _reject_and_symmetrize_pool(env)

    # Initial reset into regular condition (0)
    all_ids = torch.arange(env.num_envs, device=env.device)
    reg_idx = torch.nonzero(env._smp_gsi_pool_condition_ids == 0, as_tuple=False).flatten()
    chosen = reg_idx[torch.randint(0, reg_idx.numel(), (env.num_envs,), device=env.device)]
    prime_sim_and_buffer(env, all_ids, env._smp_gsi_pool[chosen])


@torch.no_grad()
def gsi_refresh(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, num_samples: int = 1024) -> None:
    """Global interval event: FIFO-refresh primary half of GSI pool and regenerate its mirror half."""
    del env_ids
    pool: torch.Tensor = env._smp_gsi_pool
    conds: torch.Tensor = env._smp_gsi_pool_condition_ids
    half = pool.shape[0] // 2
    primary_samples = min(max(1, num_samples // 2), half)
    batch_size = int(env._smp_gsi_batch_size)
    head = int(env._smp_gsi_head) % half
    slot_idx = (torch.arange(primary_samples, device=env.device) + head) % half
    new_conds = slot_idx % len(RP1_SMP_CONDITIONS)
    for start in range(0, primary_samples, batch_size):
        slots = slot_idx[start : start + batch_size]
        cids = new_conds[start : start + batch_size]
        pool[slots] = _ddpm_sample(env, len(slots), cids)
        conds[slots] = cids
    env._smp_gsi_head = (head + primary_samples) % half
    _reject_and_symmetrize_pool(env)


def _select_first_non_empty(masks: tuple[torch.Tensor, ...]) -> torch.Tensor:
    selected = masks[-1]
    for mask in reversed(masks[:-1]):
        selected = torch.where(mask.any(dim=1, keepdim=True), mask, selected)
    return selected


@torch.no_grad()
def condition_matched_gsi_reset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    command: torch.Tensor,
    *,
    linear_std: float = 1.0,
    yaw_std: float = 3.14,
    command_threshold: float = 0.1,
    low_speed_threshold: float = 0.2,
    top_k: int = 64,
) -> None:
    """Match reset commands ``[vx, vy, wz]`` against the 3-cond GSI pool with top-k sampling."""
    n = int(env_ids.numel())
    if n == 0 or not hasattr(env, "_smp_gsi_pool"):
        return

    pool: torch.Tensor = env._smp_gsi_pool
    pool_conds: torch.Tensor = env._smp_gsi_pool_condition_ids
    mean_vel_xy, mean_yaw, mean_speed = env._smp_gsi_stats
    pool_mag = mean_speed + mean_yaw.abs()
    low_pool = (pool_mag < low_speed_threshold).unsqueeze(0)

    target_cmd = command.index_select(0, env_ids)
    target_xy, target_yaw = target_cmd[:, :2], target_cmd[:, 2]
    target_cond = classify_motion_conditions(target_cmd)

    selected = torch.empty(n, dtype=torch.long, device=env.device)
    for start in range(0, n, GSI_MATCH_CHUNK_SIZE):
        end = min(start + GSI_MATCH_CHUNK_SIZE, n)
        txy, tyaw, tcond = target_xy[start:end], target_yaw[start:end], target_cond[start:end]
        tspeed = torch.linalg.vector_norm(txy, dim=-1)
        low_cmd = (tspeed + tyaw.abs()) < low_speed_threshold

        lin_err = torch.sum(torch.square(mean_vel_xy.unsqueeze(0) - txy.unsqueeze(1)), dim=-1)
        yaw_err = torch.square(mean_yaw.unsqueeze(0) - tyaw.unsqueeze(1))
        vec_err = torch.sqrt(lin_err / (linear_std**2) + yaw_err / (yaw_std**2))

        lin_ok = (tspeed < command_threshold).unsqueeze(1) | (torch.matmul(txy, mean_vel_xy.T) > 0.0)
        yaw_ok = (tyaw.abs() < command_threshold).unsqueeze(1) | (tyaw.unsqueeze(1) * mean_yaw.unsqueeze(0) > 0.0)
        all_ok = torch.ones_like(lin_ok)

        dyn_mask = _select_first_non_empty((lin_ok & yaw_ok, lin_ok, yaw_ok, all_ok))
        stand_mask = _select_first_non_empty((low_pool.expand_as(all_ok), all_ok))
        cand_mask = torch.where(low_cmd.unsqueeze(1), stand_mask, dyn_mask)

        cond_mask = pool_conds.unsqueeze(0) == tcond.unsqueeze(1)
        cand_mask = _select_first_non_empty((cand_mask & cond_mask, cond_mask, cand_mask))

        k = min(top_k, cand_mask.shape[1])
        topk_idx = torch.topk(vec_err.masked_fill(~cand_mask, torch.inf), k=k, dim=1, largest=False, sorted=True).indices
        counts = cand_mask.sum(dim=1).clamp_max(k)
        ranks = torch.floor(torch.rand(end - start, device=env.device) * counts.float()).long()
        selected[start:end] = topk_idx.gather(1, ranks.unsqueeze(1)).squeeze(1)

    prime_sim_and_buffer(env, env_ids, pool[selected])
