# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RP1-specific configuration for the manager-based SMP locomotion task."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.roboparty import RP1_24DOF_BODY_ORDER, RP1_24DOF_CFG, RP1_24DOF_JOINT_ORDER
from robolab.tasks.direct.base.scene_cfg import configure_self_contact_sensors
from robolab.utils.physics import PhysicsPresetCfg

from .smp_env_cfg import SmpEnvCfg, SmpSceneCfg

DEFAULT_SMP_PRIOR_CKPT = os.path.join(ROBOLAB_ROOT_DIR, "data", "motions", "rp1_smp", "rp1_prior.pt")

RP1_SMP_ACTION_SCALE: dict[str, float] = {
    ".*_hip_pitch_joint": 0.22,
    ".*_hip_roll_joint": 0.167,
    ".*_hip_yaw_joint": 0.35,
    ".*_knee_joint": 0.20,
    ".*_ankle_pitch_joint": 0.50,
    ".*_ankle_roll_joint": 0.15,
    "waist_.*_joint": 0.125,
    ".*_(shoulder|elbow|wrist).*": 0.25,
}

RP1_SMP_GRAVEL_TERRAIN_CFG = TerrainGeneratorCfg(
    curriculum=False,
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    use_cache=False,
    sub_terrains={
        "gravel": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=1.0,
            noise_range=(0.02, 0.05),
            noise_step=0.02,
            border_width=0.25,
        ),
    },
)


def _rp1_smp_robot_cfg() -> ArticulationCfg:
    """RP1 robot configuration with SMP actuator damping values."""

    robot = RP1_24DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    actuator = robot.actuators["all_joints"].copy()
    actuator.damping = {
        ".*(waist|hip_roll).*": 7.5,
        ".*_hip_pitch_joint": 4.5,
        ".*_knee_joint": 5.0,
        ".*(hip_yaw|shoulder_pitch).*": 2.5,
        ".*_ankle_(pitch|roll).*": 1.5,
        ".*(shoulder_(roll|yaw)|elbow|wrist).*": 0.75,
    }
    robot.actuators["all_joints"] = actuator
    return robot


@configclass
class RP1SmpSceneCfg(SmpSceneCfg):
    """RP1 24DoF scene using SMP gravel terrain."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=RP1_SMP_GRAVEL_TERRAIN_CFG,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = _rp1_smp_robot_cfg()
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=False)


@configclass
class RP1SmpEnvCfg(SmpEnvCfg):
    """RP1 24DoF SMP rough-terrain locomotion configuration."""

    scene: RP1SmpSceneCfg = RP1SmpSceneCfg(num_envs=4096, env_spacing=2.5)

    def __post_init__(self):
        super().__post_init__()
        self.actions.joint_pos.joint_names = list(RP1_24DOF_JOINT_ORDER)
        self.actions.joint_pos.preserve_order = True
        self.actions.joint_pos.scale = RP1_SMP_ACTION_SCALE
        self.events.scale_armature.params["asset_cfg"].joint_names = list(RP1_24DOF_JOINT_ORDER)
        self.events.scale_pd_gains.params["asset_cfg"].joint_names = list(RP1_24DOF_JOINT_ORDER)
        self.events.init_smp_state.params["ckpt_path"] = DEFAULT_SMP_PRIOR_CKPT
        configure_self_contact_sensors(self.scene, "contact_forces", self.sim.dt, RP1_24DOF_BODY_ORDER)


@configclass
class RP1SmpEnvCfg_PLAY(RP1SmpEnvCfg):
    """RP1 SMP playback and policy export configuration."""

    def __post_init__(self):
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        super().__post_init__()
        self.scene.num_envs = 1
        self.sim.physics = PhysicsPresetCfg()
        self.episode_length_s = 40.0
        self.observations.policy.frame.params["add_noise"] = False
        self.events.init_smp_state = None
        self.events.push_robot = None
        self.events.gsi_refresh = None
        self.events.scale_pd_gains = None
        self.commands.twist.use_gsi_reset = False
        self.commands.twist.fixed_command = (0.8, 0.0, 0.0)
        self.rewards.smp_locomotion = None
