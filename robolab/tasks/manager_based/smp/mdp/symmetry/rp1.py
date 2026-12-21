# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""RP1 SMP frame-major observation and action symmetry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from robolab.assets.robots.roboparty import RP1_24DOF_JOINT_ORDER
from robolab.tasks.direct.base.mdp.symmetry.rp1 import mirror_joints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

RP1_NUM_JOINTS = len(RP1_24DOF_JOINT_ORDER)
RP1_ACTOR_FRAME_DIM = 9 + 3 * RP1_NUM_JOINTS  # 81
RP1_CRITIC_FRAME_DIM = RP1_ACTOR_FRAME_DIM + 3  # 84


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
