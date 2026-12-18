# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RP1 24-DoF 3-condition SMP rough-terrain locomotion environment configuration."""

from __future__ import annotations

import os

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR

from robolab import ROBOLAB_ROOT_DIR
from robolab.assets.robots.roboparty import RP1_24DOF_BODY_ORDER, RP1_24DOF_CFG, RP1_24DOF_JOINT_ORDER
from robolab.tasks.direct.base import mdp as locomotion_mdp
from robolab.tasks.direct.base.scene_cfg import configure_self_contact_sensors
from robolab.utils.physics import PhysicsPresetCfg, RoughPhysicsPresetCfg

from . import gsi, mdp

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
    """RP1 24-DoF robot config with validated SMP hip_pitch (4.5) and knee (5.0) damping."""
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
class RP1SmpSceneCfg(InteractiveSceneCfg):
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
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    twist = mdp.RP1SmpTwistCommandCfg()


@configclass
class ActionsCfg:
    joint_pos = isaac_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(RP1_24DOF_JOINT_ORDER),
        preserve_order=True,
        scale=RP1_SMP_ACTION_SCALE,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        frame = ObsTerm(
            func=mdp.RP1SmpHistoryObs,
            params={"command_name": "twist", "history_length": 10, "include_base_lin_vel": False, "add_noise": True},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        frame = ObsTerm(
            func=mdp.RP1SmpHistoryObs,
            params={"command_name": "twist", "history_length": 10, "include_base_lin_vel": True, "add_noise": False},
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventsCfg:
    physics_material = EventTerm(
        func=locomotion_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.6),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": False,
        },
    )
    randomize_com = EventTerm(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["base_link", "waist_yaw_link"]),
            "com_range": {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (-0.03, 0.03)},
        },
    )
    scale_link_mass = EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )
    scale_armature = EventTerm(
        func=isaac_mdp.randomize_joint_parameters,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(RP1_24DOF_JOINT_ORDER)),
            "friction_distribution_params": (1.0, 1.0),
            "armature_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    init_smp_state = EventTerm(
        func=gsi.init_smp_state,
        mode="startup",
        params={
            "ckpt_path": DEFAULT_SMP_PRIOR_CKPT,
            "gsi_buffer_size": 4608,
            "gsi_batch_size": 1024,
            "compile_model": True,
        },
    )
    reset_scene = EventTerm(func=isaac_mdp.reset_scene_to_default, mode="reset")
    scale_pd_gains = EventTerm(
        func=isaac_mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(RP1_24DOF_JOINT_ORDER)),
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=isaac_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )
    gsi_refresh = EventTerm(
        func=gsi.gsi_refresh,
        mode="interval",
        interval_range_s=(48.0, 48.0),  # 2400 steps at 50 Hz
        is_global_time=True,
        params={"num_samples": 1024},
    )


@configclass
class RewardsCfg:
    smp_locomotion = RewTerm(
        func=mdp.smp_locomotion_reward,
        weight=1.0,
        params={
            "command_name": "twist",
            "sensor_name": "contact_forces",
            "torso_cfg": SceneEntityCfg("robot", body_names=["waist_yaw_link"]),
            "foot_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "foot_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "action_rate_alpha": 0.08,
            "torso_gravity_alpha": 2.5,
            "torso_ang_vel_alpha": 0.25,
        },
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    base_too_low = DoneTerm(func=isaac_mdp.root_height_below_minimum, params={"minimum_height": 0.45})
    bad_orientation = DoneTerm(func=isaac_mdp.bad_orientation, params={"limit_angle": 1.3})
    pelvis_contact = DoneTerm(
        func=isaac_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link"]), "threshold": 1.0},
    )


@configclass
class RP1SmpEnvCfg(ManagerBasedRLEnvCfg):
    """RP1 24-DoF 3-condition SMP locomotion environment."""

    scene: RP1SmpSceneCfg = RP1SmpSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physics = RoughPhysicsPresetCfg()
        self.sim.use_newton_actuators = False
        self.scene.contact_forces.update_period = self.sim.dt
        configure_self_contact_sensors(self.scene, "contact_forces", self.sim.dt, RP1_24DOF_BODY_ORDER)


@configclass
class RP1SmpEnvCfg_PLAY(RP1SmpEnvCfg):
    """Playback and policy export configuration for RP1 24-DoF SMP."""

    def __post_init__(self):
        self.scene.num_envs = 1
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        super().__post_init__()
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
