# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlSymmetryCfg,
)

from ..mdp.symmetry import rp1


@configclass
class RP1_24DoFFlatAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    class_name = "OnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 9001
    save_interval = 1000
    experiment_name = "rp1_24dof_flat"
    logger = "wandb"
    neptune_project = "robolab"
    wandb_project = "rp1_24dof_flat"
    clip_actions = 100.0
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=rp1.data_augmentation_func,
        ),
        rnd_cfg=None,
    )


@configclass
class RP1_24DoFRoughAgentCfg(RslRlOnPolicyRunnerCfg):
    seed = 42
    class_name = "OnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 9001
    save_interval = 1000
    experiment_name = "rp1_24dof_rough"
    logger = "wandb"
    neptune_project = "robolab"
    wandb_project = "rp1_24dof_rough"
    clip_actions = 100.0
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        normalize_advantage_per_mini_batch=False,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func=rp1.data_augmentation_func,
        ),
        rnd_cfg=None,
    )


@configclass
class RP1FlatAgentCfg(RP1_24DoFFlatAgentCfg):
    experiment_name = "rp1_28dof_flat"
    wandb_project = "rp1_28dof_flat"


@configclass
class RP1RoughAgentCfg(RP1_24DoFRoughAgentCfg):
    experiment_name = "rp1_28dof_rough"
    wandb_project = "rp1_28dof_rough"
