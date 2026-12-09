# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

import math

import torch
from isaaclab.envs.mdp import randomize_rigid_body_material as _BaseRandomizeRigidBodyMaterial


def _as_torch(value):
    return value.torch if hasattr(value, "torch") else value


def randomize_default_joint_pos(env, env_ids, offset_range=(-0.01, 0.01)):
    robot = env.scene["robot"]
    default = _as_torch(robot.data.default_joint_pos)
    if not hasattr(robot.data, "default_joint_pos_nominal"):
        robot.data.default_joint_pos_nominal = default[0].clone()
    if env_ids is None:
        env_ids = torch.arange(default.shape[0], device=default.device)
    default[env_ids] += torch.empty_like(default[env_ids]).uniform_(*offset_range)
    if hasattr(env, "action_manager"):
        term = env.action_manager.get_term("joint_pos")
        term._offset[env_ids] = default[env_ids][:, term._joint_ids]


def randomize_foot_torsional_friction(env, env_ids, friction_range=(0.005, 0.2), foot_body_names=None):
    if getattr(env.scene["robot"].data, "__backend_name__", None) != "newton":
        return

    import warp as wp
    from newton import ModelFlags

    solver = env.sim.physics_manager._solver
    model = solver.mj_model
    if foot_body_names is None:
        geom_names = [model.geom(i).name or "" for i in range(model.ngeom)]
        foot_geoms = [i for i, name in enumerate(geom_names) if "/left_foot_" in name or "/right_foot_" in name]
    else:
        foot_body_names = tuple(foot_body_names)
        foot_geoms = [
            i for i, body_id in enumerate(model.geom_bodyid)
            if (model.body(int(body_id)).name or "").endswith(foot_body_names)
        ]
    if not foot_geoms:
        raise RuntimeError("No foot collision geometries found for torsional friction randomization")

    mapping = wp.to_torch(solver.mjc_geom_to_newton_shape).long()
    friction = wp.to_torch(solver.model.shape_material_mu_torsional)
    geom_body = wp.to_torch(solver.mjw_model.geom_bodyid)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=friction.device)
    shapes = mapping[env_ids][:, foot_geoms]
    if (shapes < 0).any():
        raise RuntimeError("Foot collision geometries are missing Newton shapes")
    values = torch.empty(len(env_ids), device=friction.device).uniform_(
        math.log(friction_range[0]), math.log(friction_range[1])
    ).exp_()
    friction[shapes] = values[:, None]
    # Equal-priority contacts use the larger coefficient from foot and terrain.
    ground_shapes = mapping[:, geom_body == 0].flatten()
    friction[ground_shapes[ground_shapes >= 0]] = friction_range[0]
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)


class randomize_rigid_body_material(_BaseRandomizeRigidBodyMaterial):
    """Newton-safe rigid body material randomization.

    On Newton/MJWarp, equal-priority contacts resolve friction as ``max(mu1, mu2)``.
    Clamps static ground shapes (``geom_body == 0``) to at most the lower bound of
    ``static_friction_range`` so low-friction samples (< 1.0) are not masked, and
    samples one material value per environment across selected shapes by default so
    multi-capsule feet share a consistent sole friction.
    """

    def __call__(
        self,
        env,
        env_ids,
        static_friction_range,
        dynamic_friction_range,
        restitution_range,
        num_buckets,
        asset_cfg,
        make_consistent=False,
        per_shape=False,
    ):
        if getattr(self.asset.data, "__backend_name__", None) != "newton":
            return super().__call__(
                env,
                env_ids,
                static_friction_range,
                dynamic_friction_range,
                restitution_range,
                num_buckets,
                asset_cfg,
                make_consistent,
            )

        import warp as wp
        from newton import ModelFlags
        from newton.solvers import SolverKamino

        impl = self._impl
        solver = impl._newton_manager._solver
        if isinstance(solver, SolverKamino):
            return super().__call__(
                env,
                env_ids,
                static_friction_range,
                dynamic_friction_range,
                restitution_range,
                num_buckets,
                asset_cfg,
                make_consistent,
            )

        device = env.device
        if env_ids is None:
            env_ids = slice(None)
        env_rows = env_ids if isinstance(env_ids, slice) else env_ids[:, None]
        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)

        shape_idx = impl._shape_indices.to(device)
        friction_view = wp.to_torch(impl._friction_binding)
        restitution_view = wp.to_torch(impl._restitution_binding)

        sample_shape = (num_envs, len(shape_idx)) if per_shape else (num_envs, 1)
        low_mu, high_mu = float(static_friction_range[0]), float(static_friction_range[1])
        low_r, high_r = float(restitution_range[0]), float(restitution_range[1])
        friction_view[env_rows, shape_idx] = torch.empty(sample_shape, device=device).uniform_(low_mu, high_mu)
        restitution_view[env_rows, shape_idx] = torch.empty(sample_shape, device=device).uniform_(low_r, high_r)

        # Equal-priority contacts in MuJoCo/MJWarp resolve friction as max(mu1, mu2).
        if hasattr(solver, "mjc_geom_to_newton_shape") and hasattr(solver, "mjw_model"):
            mapping = wp.to_torch(solver.mjc_geom_to_newton_shape).long()
            geom_body = wp.to_torch(solver.mjw_model.geom_bodyid)
            all_mu = wp.to_torch(solver.model.shape_material_mu)
            ground_shapes = mapping[:, geom_body == 0].flatten()
            valid_ground = ground_shapes[ground_shapes >= 0]
            if valid_ground.numel() > 0:
                all_mu[valid_ground] = torch.clamp(all_mu[valid_ground], max=low_mu)

        impl._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
