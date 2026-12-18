# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pretrain the 3-condition RP1 24-DoF diffusion motion prior for SMP locomotion.

Pure PyTorch script (does not launch Isaac Lab):

    python robolab/scripts/smp/pretrain.py
"""

from __future__ import annotations

import argparse
import importlib.util
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

ROBOLAB_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROBOLAB_ROOT / "data" / "motions" / "rp1_smp"

# RP1 24-DoF joint order matching robolab/assets/robots/roboparty.py (kept local so pretrain needs no Isaac Lab import).
RP1_24DOF_JOINT_ORDER: tuple[str, ...] = (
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


def _load_prior_module():
    prior_path = ROBOLAB_ROOT / "robolab" / "tasks" / "manager_based" / "smp" / "prior.py"
    spec = importlib.util.spec_from_file_location("smp_prior", prior_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_file_weights(sample_weights_file: Path | None, npz_files: list[Path]) -> dict[Path, float] | None:
    if not sample_weights_file:
        return None
    with sample_weights_file.open("r", encoding="utf-8") as f:
        weights_map = yaml.safe_load(f).get("weights", {})
    raw = {Path(k).name: float(v) for k, v in weights_map.items()}
    if any(v <= 0.0 for v in raw.values()):
        raise ValueError(f"{sample_weights_file}: all sample weights must be positive.")
    missing = [p.name for p in npz_files if p.name not in raw]
    if missing:
        raise ValueError(f"{sample_weights_file}: missing weights for {missing}.")
    return {p: raw[p.name] for p in npz_files}


def _canonical_clip_group(stem: str) -> str:
    """Map an original clip and its mirrored twin (``_mirrored`` / ``_M``) to the same group."""
    for suffix in ("_mirrored", "_M"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


class MotionWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Pre-windowed motion clips normalized to [-1, 1] using q_low / q_high quantiles."""

    def __init__(
        self,
        data_dir: Path,
        norm_stats_file: Path,
        sample_weights_file: Path | None,
        condition_names: tuple[str, ...],
    ) -> None:
        npz_files = sorted(data_dir.glob("*.npz"))
        if not npz_files:
            raise FileNotFoundError(f"No NPZ motion files found in {data_dir}.")

        cond_to_id = {name: i for i, name in enumerate(condition_names)}
        file_weights = _load_file_weights(sample_weights_file, npz_files)

        chunks, cond_chunks, weight_chunks, group_chunks = [], [], [], []
        self.window_size = self.feature_dim = 0
        for npz_file in npz_files:
            with np.load(npz_file, allow_pickle=False) as npz:
                windows = npz["windows"].astype(np.float32, copy=False)
                cond = str(np.asarray(npz["motion_condition"]).reshape(-1)[0])
            if windows.ndim != 3:
                raise ValueError(f"{npz_file.name}: expected (N, W, F) windows, got {windows.shape}.")
            if self.window_size == 0:
                self.window_size, self.feature_dim = int(windows.shape[1]), int(windows.shape[2])
            elif (windows.shape[1], windows.shape[2]) != (self.window_size, self.feature_dim):
                raise ValueError(f"{npz_file.name}: shape mismatch {windows.shape}.")
            if cond not in cond_to_id:
                raise ValueError(f"{npz_file.name}: invalid motion_condition={cond!r}.")
            chunks.append(windows)
            cond_chunks.append(np.full((windows.shape[0],), cond_to_id[cond], dtype=np.int64))
            group_chunks.extend([_canonical_clip_group(npz_file.stem)] * windows.shape[0])
            if file_weights is not None:
                weight_chunks.append(
                    np.full((windows.shape[0],), file_weights[npz_file] / max(windows.shape[0], 1), dtype=np.float32)
                )

        with np.load(norm_stats_file, allow_pickle=False) as stats:
            self.q_low = stats["q_low"].astype(np.float32)
            self.q_high = stats["q_high"].astype(np.float32)
        if self.q_low.shape != (self.feature_dim,) or self.q_high.shape != (self.feature_dim,):
            raise ValueError(f"{norm_stats_file}: quantile shape does not match feature_dim={self.feature_dim}.")
        if not (np.isfinite(self.q_low).all() and np.isfinite(self.q_high).all()) or np.any(self.q_high <= self.q_low):
            raise ValueError(f"{norm_stats_file}: invalid normalization bounds.")

        data = np.concatenate(chunks, axis=0)
        if not np.isfinite(data).all():
            raise ValueError("Motion windows contain NaN or Inf.")
        self.windows = torch.from_numpy(2.0 * (data - self.q_low) / (self.q_high - self.q_low) - 1.0)
        self.condition_ids = torch.from_numpy(np.concatenate(cond_chunks, axis=0))
        self.sample_weights = torch.from_numpy(np.concatenate(weight_chunks, axis=0)) if weight_chunks else None
        self.clip_groups: tuple[str, ...] = tuple(group_chunks)

    def __len__(self) -> int:
        return self.windows.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.windows[idx], self.condition_ids[idx]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretrain the RP1 24-DoF 3-condition SMP diffusion prior.")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_ROOT / "clips")
    parser.add_argument("--norm_stats", type=Path, default=DEFAULT_DATA_ROOT / "norm_stats.npz")
    parser.add_argument("--sample_weights", type=Path, default=DEFAULT_DATA_ROOT / "sample_weights.yaml")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA_ROOT / "rp1_prior.pt")
    parser.add_argument("--epochs", type=int, default=15001)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--num_noise_samples", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_timesteps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.0,
        help="Fraction of clip groups (original + mirror paired) held out for validation (0.0 trains on all clips).",
    )
    parser.add_argument("--log_interval", type=int, default=1000)
    return parser.parse_args()


def _split_indices_by_clip_group(
    clip_groups: tuple[str, ...], val_ratio: float, seed: int
) -> tuple[list[int], list[int]]:
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"--val_ratio must be in [0.0, 1.0), got {val_ratio}.")
    if val_ratio == 0.0:
        return list(range(len(clip_groups))), []
    unique_groups = sorted(set(clip_groups))
    if len(unique_groups) < 2:
        raise ValueError("Cannot split by clip group with fewer than 2 unique clip groups.")
    rng = random.Random(seed)
    rng.shuffle(unique_groups)
    n_val = max(1, min(len(unique_groups) - 1, int(round(len(unique_groups) * val_ratio))))
    val_groups = set(unique_groups[:n_val])
    train_idx = [i for i, g in enumerate(clip_groups) if g not in val_groups]
    val_idx = [i for i, g in enumerate(clip_groups) if g in val_groups]
    return train_idx, val_idx


def _diffusion_l1_loss(model, scheduler, x_0: torch.Tensor, cond_ids: torch.Tensor, k: int) -> torch.Tensor:
    bsz = x_0.shape[0]
    x_exp = x_0[:, None].expand(bsz, k, *x_0.shape[1:]).reshape(bsz * k, *x_0.shape[1:])
    c_exp = cond_ids[:, None].expand(bsz, k).reshape(bsz * k)
    t = scheduler.sample_timesteps(bsz * k, x_0.device)
    noise = torch.randn_like(x_exp)
    return F.l1_loss(model(scheduler.add_noise(x_exp, noise, t), t, c_exp), noise)


def main() -> None:
    args = _parse_args()
    prior = _load_prior_module()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MotionWindowDataset(args.data_dir, args.norm_stats, args.sample_weights, prior.RP1_SMP_CONDITIONS)
    train_indices, val_indices = _split_indices_by_clip_group(dataset.clip_groups, args.val_ratio, args.seed)
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices) if val_indices else None

    sampler = None
    if dataset.sample_weights is not None:
        train_weights = dataset.sample_weights[torch.as_tensor(train_indices, dtype=torch.long)]
        sampler = WeightedRandomSampler(train_weights.double(), num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False) if val_ds is not None else None

    model = prior.DiffusionDenoiser(
        feature_dim=dataset.feature_dim,
        window_size=dataset.window_size,
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        condition_names=prior.RP1_SMP_CONDITIONS,
    ).to(device)
    scheduler = prior.DDPMScheduler(num_timesteps=args.num_timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(
        f"[SMP Pretrain] device={device} windows={len(dataset)} (train={len(train_indices)}, val={len(val_indices)}) "
        f"dim=({dataset.window_size}, {dataset.feature_dim}) params={sum(p.numel() for p in model.parameters()):,}"
    )

    for epoch in range(args.epochs):
        model.train()
        train_loss, steps = 0.0, 0
        for windows, cond_ids in train_loader:
            windows, cond_ids = windows.to(device), cond_ids.to(device, dtype=torch.long)
            loss = _diffusion_l1_loss(model, scheduler, windows, cond_ids, args.num_noise_samples)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += float(loss.item())
            steps += 1

        if epoch % args.log_interval == 0 or epoch == args.epochs - 1:
            msg = f"Epoch {epoch:5d} | train={train_loss / max(steps, 1):.6f}"
            if val_loader is not None:
                model.eval()
                val_loss, vsteps = 0.0, 0
                with torch.no_grad():
                    for windows, cond_ids in val_loader:
                        windows, cond_ids = windows.to(device), cond_ids.to(device, dtype=torch.long)
                        val_loss += float(_diffusion_l1_loss(model, scheduler, windows, cond_ids, args.num_noise_samples).item())
                        vsteps += 1
                msg += f" | val={val_loss / max(vsteps, 1):.6f}"
            print(msg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": args.epochs - 1,
            "model": model.state_dict(),
            "q_low": dataset.q_low,
            "q_high": dataset.q_high,
            "cfg": {
                "feature_dim": dataset.feature_dim,
                "window_size": dataset.window_size,
                "d_model": args.d_model,
                "nhead": args.nhead,
                "num_layers": args.num_layers,
                "dropout": 0.0,
                "num_timesteps": args.num_timesteps,
                "condition_names": prior.RP1_SMP_CONDITIONS,
                "robot_joint_names": RP1_24DOF_JOINT_ORDER,
                "robot_ee_body_names": prior.RP1_SMP_EE_BODY_NAMES,
                "motion_fps": prior.RP1_SMP_FPS,
            },
        },
        args.output,
    )
    print(f"[SMP Pretrain] Saved prior checkpoint to {args.output}")


if __name__ == "__main__":
    main()
