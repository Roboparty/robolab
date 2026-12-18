# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Convert HHTools RP1 24-DoF CSV/PKL exports into SMP 20-frame windowed .npz clips.

Reuses ``robolab/scripts/tools/hhtools/convert_motion.py`` for HHTools parsing,
50 Hz resampling, and MuJoCo forward kinematics:

    python robolab/scripts/smp/prepare_data.py -f /path/to/walk.csv \\
        -o robolab/data/motions/rp1_smp/clips/walk.npz --condition regular --mirror
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROBOLAB_ROOT = Path(__file__).resolve().parents[2]
SMP_CONDITIONS = ("regular", "lateral_left", "lateral_right")
SMP_EE_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "left_wrist_link",
    "right_wrist_link",
)
RP1_24DOF_JOINT_ORDER = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_joint",
)
RP1_24DOF_BODY_ORDER = ("base_link", *(n.removesuffix("_joint") + "_link" for n in RP1_24DOF_JOINT_ORDER))
_MIRROR_IDX = [
    6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 12, 13, 19, 20, 21, 22, 23, 14, 15, 16, 17, 18
]
_MIRROR_SIGN = np.array([1.0 if n.endswith("ankle_pitch_joint") else -1.0 for n in RP1_24DOF_JOINT_ORDER], dtype=np.float32)


def _load_convert_motion():
    path = ROBOLAB_ROOT / "scripts" / "tools" / "hhtools" / "convert_motion.py"
    spec = importlib.util.spec_from_file_location("hhtools_convert_motion", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_rp1_24dof_mujoco():
    mjcf = ROBOLAB_ROOT / "data" / "robots" / "roboparty" / "rp1" / "mjcf" / "robot_24dof.xml"
    spec = mujoco.MjSpec.from_file(str(mjcf.resolve()))
    spec.compiler.fusestatic = False
    return spec.compile(), list(RP1_24DOF_JOINT_ORDER), list(RP1_24DOF_BODY_ORDER)


def build_smp_windows(motion: dict[str, np.ndarray], window_size: int = 20, stride: int = 1) -> np.ndarray:
    """Slice 50 Hz FK trajectories into ``(N, W, 54)`` last-frame heading-aligned windows."""
    body_names = list(motion["body_names"].astype(str))
    ee_ids = [body_names.index(name) for name in SMP_EE_BODY_NAMES]

    root_pos = motion["body_pos_w"][:, 0].astype(np.float64)
    root_quat = motion["body_quat_w"][:, 0].astype(np.float64)  # xyzw
    root_lin_vel = motion["body_lin_vel_w"][:, 0].astype(np.float64)
    root_ang_vel = motion["body_ang_vel_w"][:, 0].astype(np.float64)
    ee_pos = motion["body_pos_w"][:, ee_ids].astype(np.float64)
    joint_pos = motion["joint_pos"].astype(np.float64)

    num_frames = len(joint_pos)
    if num_frames < window_size:
        raise ValueError(f"Motion has only {num_frames} frames; need at least window_size={window_size}.")

    starts = range(0, num_frames - window_size + 1, stride)
    windows = np.empty((len(starts), window_size, 54), dtype=np.float32)
    for out_idx, s in enumerate(starts):
        sl = slice(s, s + window_size)
        q_end = root_quat[s + window_size - 1]
        yaw = np.arctan2(2.0 * (q_end[3] * q_end[2] + q_end[0] * q_end[1]), 1.0 - 2.0 * (q_end[1] ** 2 + q_end[2] ** 2))
        r_inv = Rotation.from_euler("z", -yaw)

        pos_local = r_inv.apply(root_pos[sl] - root_pos[s + window_size - 1])
        pos_local[:, 2] = root_pos[sl, 2]
        rot_mat = (r_inv * Rotation.from_quat(root_quat[sl])).as_matrix()
        rot_6d = np.concatenate([rot_mat[:, :, 0], rot_mat[:, :, 2]], axis=-1)
        ee_local = r_inv.apply((ee_pos[sl] - root_pos[sl, None, :]).reshape(-1, 3)).reshape(window_size, 15)
        lin_local = r_inv.apply(root_lin_vel[sl])
        ang_local = r_inv.apply(root_ang_vel[sl])
        windows[out_idx] = np.concatenate([pos_local, rot_6d, joint_pos[sl], ee_local, lin_local, ang_local], axis=-1)
    return windows


def mirror_smp_windows(windows: np.ndarray) -> np.ndarray:
    """Sagittal left-right mirror of ``(N, W, 54)`` RP1 SMP feature windows."""
    out = windows.copy()
    out[..., 0:3] *= np.array([1.0, -1.0, 1.0], dtype=np.float32)
    out[..., 3:9] *= np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float32)
    out[..., 9:33] = windows[..., 9:33][..., _MIRROR_IDX] * _MIRROR_SIGN
    ee = windows[..., 33:48].reshape(*windows.shape[:-1], 5, 3)
    out[..., 33:48] = (ee[..., [1, 0, 2, 4, 3], :] * np.array([1.0, -1.0, 1.0], dtype=np.float32)).reshape(
        *windows.shape[:-1], 15
    )
    out[..., 48:51] *= np.array([1.0, -1.0, 1.0], dtype=np.float32)
    out[..., 51:54] *= np.array([-1.0, 1.0, -1.0], dtype=np.float32)
    return out


def _save_clip(path: Path, windows: np.ndarray, condition: str, stride: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        windows=windows.astype(np.float32),
        stride=np.asarray([stride], dtype=np.int64),
        motion_condition=np.asarray(condition),
        joint_names=np.asarray(RP1_24DOF_JOINT_ORDER),
        ee_body_names=np.asarray(SMP_EE_BODY_NAMES),
        feature_dims=np.asarray([3, 6, 24, 15, 3, 3], dtype=np.int64),
        feature_dim=np.asarray([54], dtype=np.int64),
        window_size=np.asarray([windows.shape[1]], dtype=np.int64),
        fps=np.asarray([50], dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", "-f", type=Path, required=True, help="HHTools RP1 24-DoF .csv or .pkl export.")
    parser.add_argument("--output_file", "-o", type=Path, required=True, help="Output SMP .npz clip path.")
    parser.add_argument("--condition", choices=SMP_CONDITIONS, default="regular")
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--mirror", action="store_true", help="Also save a sagittal-mirrored *_mirrored.npz clip.")
    args = parser.parse_args()

    cm = _load_convert_motion()
    times, joint_q, source_names, _ = cm.load_motion(args.input_file)
    joint_q = cm.resample_motion(times, joint_q, 50.0, keep_last=False)
    model, joint_names, body_names = _load_rp1_24dof_mujoco()
    motion = cm.convert_motion(model, joint_names, body_names, joint_q, source_names, 50.0)
    windows = build_smp_windows(motion, window_size=args.window_size, stride=args.stride)
    _save_clip(args.output_file, windows, args.condition, args.stride)
    print(f"Saved {args.output_file}: {windows.shape[0]} windows ({args.condition})")

    if args.mirror:
        mirrored_cond = {"lateral_left": "lateral_right", "lateral_right": "lateral_left"}.get(args.condition, args.condition)
        mirror_path = args.output_file.with_name(f"{args.output_file.stem}_mirrored{args.output_file.suffix}")
        _save_clip(mirror_path, mirror_smp_windows(windows), mirrored_cond, args.stride)
        print(f"Saved {mirror_path}: {windows.shape[0]} windows ({mirrored_cond})")


if __name__ == "__main__":
    main()
