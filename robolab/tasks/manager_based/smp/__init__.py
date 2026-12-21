# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Registration for RP1 24-DoF SMP locomotion tasks."""

import gymnasium as gym

from . import agents

gym.register(
    id="RP1_24DoF-SMP",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rp1_smp_env_cfg:RP1SmpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rp1_smp_agent_cfg:RP1SmpAgentCfg",
    },
)

gym.register(
    id="RP1_24DoF-SMP-Play",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rp1_smp_env_cfg:RP1SmpEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rp1_smp_agent_cfg:RP1SmpAgentCfg",
    },
)
