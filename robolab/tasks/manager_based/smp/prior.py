# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure-PyTorch diffusion motion prior, DDPM scheduler, loader, and normalizer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RP1_SMP_CONDITIONS: tuple[str, ...] = ("regular", "lateral_left", "lateral_right")
RP1_SMP_EE_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "waist_yaw_link",
    "left_wrist_link",
    "right_wrist_link",
)
RP1_SMP_WINDOW_SIZE = 20
RP1_SMP_FEATURE_DIM = 3 + 6 + 24 + len(RP1_SMP_EE_BODY_NAMES) * 3 + 3 + 3  # 54
RP1_SMP_FPS = 50


# ---------------------------------------------------------------------------
# Cosine DDPM scheduler
# ---------------------------------------------------------------------------


def _cosine_betas(num_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    """Nichol & Dhariwal cosine beta schedule (s = 0.008)."""

    def alpha_bar(t: float) -> float:
        return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2

    betas = [
        min(1.0 - alpha_bar((i + 1) / num_timesteps) / alpha_bar(i / num_timesteps), max_beta)
        for i in range(num_timesteps)
    ]
    return torch.tensor(betas, dtype=torch.float32)


class DDPMScheduler(nn.Module):
    """Minimal cosine-schedule DDPM noise scheduler."""

    def __init__(self, num_timesteps: int = 50) -> None:
        super().__init__()
        self.num_timesteps = num_timesteps
        betas = _cosine_betas(num_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))
        self.register_buffer("posterior_variance", betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer(
            "posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        self.register_buffer(
            "posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

    def add_noise(self, x_0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        shape = (-1, *([1] * (x_0.ndim - 1)))
        return self.sqrt_alphas_cumprod[t].view(shape) * x_0 + self.sqrt_one_minus_alphas_cumprod[t].view(shape) * noise

    def step(self, eps: torch.Tensor, x_t: torch.Tensor, t: int) -> torch.Tensor:
        x_0_hat = self.sqrt_recip_alphas_cumprod[t] * x_t - self.sqrt_recipm1_alphas_cumprod[t] * eps
        mean = self.posterior_mean_coef1[t] * x_0_hat + self.posterior_mean_coef2[t] * x_t
        if t == 0:
            return mean
        return mean + torch.sqrt(self.posterior_variance[t]) * torch.randn_like(x_t)

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# DiT motion denoiser (preserves exact state_dict keys for prior checkpoints)
# ---------------------------------------------------------------------------


class _Timesteps(nn.Module):
    def __init__(self, num_channels: int = 256) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.num_channels // 2
        exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half
        emb = t.float()[:, None] * torch.exp(exponent)[None, :]
        return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class _TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class _AdaLayerNormSingle(nn.Module):
    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.time_proj = _Timesteps(256)
        self.timestep_embedder = _TimestepEmbedding(256, embedding_dim)
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, 6 * embedding_dim, bias=True)

    def forward(self, t: torch.Tensor, condition_embedding: torch.Tensor | None = None) -> torch.Tensor:
        t_emb = self.timestep_embedder(self.time_proj(t))
        if condition_embedding is not None:
            t_emb = t_emb + condition_embedding
        return self.linear(self.silu(t_emb.unsqueeze(1)))


class _SinusoidalPositionalEmbedding(nn.Module):
    def __init__(self, embed_dim: int, max_seq_length: int = 32) -> None:
        super().__init__()
        pos = torch.arange(max_seq_length).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2) * (-math.log(10000.0) / embed_dim))
        pe = torch.zeros(1, max_seq_length, embed_dim)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.shape[1]]


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, inner_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, inner_dim * 2, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.proj(x).chunk(2, dim=-1)
        return F.silu(a) * b


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        inner_dim = dim * mult
        self.act = _SwiGLU(dim, inner_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj_out = nn.Linear(inner_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.dropout(self.act(x)))


class _DiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, dropout: float = 0.0, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        attn_dim = num_heads * head_dim
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, attn_dim, bias=False)
        self.to_k = nn.Linear(dim, attn_dim, bias=False)
        self.to_v = nn.Linear(dim, attn_dim, bias=False)
        self.to_out = nn.Linear(attn_dim, dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps, elementwise_affine=False)
        self.ff = _FeedForward(dim, mult=4, dropout=dropout)
        self.scale_shift_table = nn.Parameter(torch.randn(1, 1, 6, dim) / dim**0.5)

    def _attn(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.to_q(x).reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(x).reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(x).reshape(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.attn_dropout(self.to_out(out.transpose(1, 2).reshape(bsz, seq, -1)))

    def forward(self, x: torch.Tensor, time_hidden_states: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table + time_hidden_states.reshape(bsz, 1, 6, -1)
        ).chunk(6, dim=-2)
        h = self.norm1(x) * (1.0 + scale_msa.squeeze(-2)) + shift_msa.squeeze(-2)
        x = x + gate_msa.squeeze(-2) * self._attn(h)
        h = self.norm2(x) * (1.0 + scale_mlp.squeeze(-2)) + shift_mlp.squeeze(-2)
        return x + gate_mlp.squeeze(-2) * self.ff(h)


class DiffusionDenoiser(nn.Module):
    """Epsilon-prediction DiT for motion windows ``(B, W, F)`` with optional categorical conditions."""

    def __init__(
        self,
        feature_dim: int,
        window_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.0,
        condition_names: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.feature_dim = feature_dim
        self.window_size = window_size
        self.condition_names = tuple(condition_names)
        self.num_conditions = len(self.condition_names)
        self.null_condition_id = self.num_conditions
        head_dim = d_model // nhead

        self.preprocess_conv = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)
        self.proj_in = nn.Linear(feature_dim, d_model, bias=False)
        self.adaln_single = _AdaLayerNormSingle(d_model)
        self.condition_embedding: nn.Embedding | None = None
        if self.num_conditions > 0:
            self.condition_embedding = nn.Embedding(self.num_conditions + 1, d_model)
            nn.init.zeros_(self.condition_embedding.weight)
        self.sequence_pos_encoder = _SinusoidalPositionalEmbedding(d_model, max_seq_length=max(window_size, 32))
        self.blocks = nn.ModuleList([_DiTBlock(d_model, nhead, head_dim, dropout=dropout) for _ in range(num_layers)])
        self.proj_out = nn.Linear(d_model, feature_dim, bias=False)
        self.postprocess_conv = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = x_t.transpose(1, 2)
        h = (self.preprocess_conv(h) + h).transpose(1, 2)
        h = self.proj_in(h)

        cond_emb = None
        if self.condition_embedding is not None:
            if condition_ids is None:
                cids = torch.full((x_t.shape[0],), self.null_condition_id, dtype=torch.long, device=x_t.device)
            else:
                cids = condition_ids.to(device=x_t.device, dtype=torch.long)
                if not torch.compiler.is_compiling() and bool(((cids < 0) | (cids > self.null_condition_id)).any()):
                    raise ValueError(f"condition_ids out of range [0, {self.null_condition_id}].")
            cond_emb = self.condition_embedding(cids)
        elif condition_ids is not None:
            raise ValueError("condition_ids provided to an unconditional denoiser.")

        time_states = self.adaln_single(t, cond_emb)
        h = self.sequence_pos_encoder(h)
        for block in self.blocks:
            h = block(h, time_states)
        h = self.proj_out(h).transpose(1, 2)
        return (self.postprocess_conv(h) + h).transpose(1, 2)


# ---------------------------------------------------------------------------
# Checkpoint loader & shared running-mean MSE normalizer
# ---------------------------------------------------------------------------


def load_denoiser(
    ckpt_path: str | Path,
    device: torch.device | str,
    *,
    expected_joint_names: tuple[str, ...] | None = None,
    expected_ee_names: tuple[str, ...] = RP1_SMP_EE_BODY_NAMES,
    expected_conditions: tuple[str, ...] = RP1_SMP_CONDITIONS,
) -> tuple[DiffusionDenoiser, DDPMScheduler, torch.Tensor, torch.Tensor, int, int]:
    """Load and validate a frozen 3-condition SMP denoiser checkpoint."""
    device = torch.device(device)
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    feature_dim = int(cfg["feature_dim"])
    window_size = int(cfg["window_size"])
    condition_names = tuple(cfg.get("condition_names", ()))

    if window_size != RP1_SMP_WINDOW_SIZE or int(cfg.get("motion_fps", RP1_SMP_FPS)) != RP1_SMP_FPS:
        raise ValueError(f"SMP prior requires W={RP1_SMP_WINDOW_SIZE} at {RP1_SMP_FPS} Hz.")
    if condition_names != expected_conditions:
        raise ValueError(f"SMP prior condition_names={condition_names!r}, expected {expected_conditions!r}.")
    if expected_joint_names is not None and tuple(cfg.get("robot_joint_names", ())) != expected_joint_names:
        raise ValueError("SMP prior robot_joint_names mismatch.")
    if tuple(cfg.get("robot_ee_body_names", ())) != expected_ee_names:
        raise ValueError("SMP prior robot_ee_body_names mismatch.")

    model = DiffusionDenoiser(
        feature_dim=feature_dim,
        window_size=window_size,
        d_model=int(cfg.get("d_model", 256)),
        nhead=int(cfg.get("nhead", 4)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.0)),
        condition_names=condition_names,
    ).to(device)
    model.load_state_dict(ckpt.get("model_ema") or ckpt["model"])
    model.eval()
    model.requires_grad_(False)

    scheduler = DDPMScheduler(num_timesteps=int(cfg.get("num_timesteps", 50))).to(device)
    q_low = torch.from_numpy(np.asarray(ckpt["q_low"], dtype=np.float32)).to(device)
    q_high = torch.from_numpy(np.asarray(ckpt["q_high"], dtype=np.float32)).to(device)
    if tuple(q_low.shape) != (feature_dim,) or tuple(q_high.shape) != (feature_dim,):
        raise ValueError(f"q_low/q_high shapes do not match feature_dim={feature_dim}.")
    return model, scheduler, q_low, q_high, feature_dim, window_size


class GlobalSharedDiffNormalizer:
    """Count-weighted running mean per diffusion timestep, shared across all conditions."""

    def __init__(
        self,
        num_timesteps: int,
        device: torch.device,
        min_value: float = 1e-4,
        max_count: int = 50_000_000,
    ) -> None:
        self.min_value = min_value
        self.max_count = max_count
        self.mean = torch.ones((num_timesteps,), device=device)
        self.count = torch.zeros((num_timesteps,), device=device, dtype=torch.long)

    def update_and_normalize(
        self,
        t: int,
        mse_per_env: torch.Tensor,
        condition_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del condition_ids
        if self.count[t] > self.max_count:
            return mse_per_env / self.mean[t].clamp(min=self.min_value)
        n = mse_per_env.numel()
        batch_mean = mse_per_env.mean()
        old_count = self.count[t].item()
        new_count = old_count + n
        if old_count == 0:
            self.mean[t] = batch_mean
        else:
            self.mean[t] = (old_count / new_count) * self.mean[t] + (n / new_count) * batch_mean
        self.count[t] = new_count
        return mse_per_env / self.mean[t].clamp(min=self.min_value)
