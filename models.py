"""Lightweight text-conditioned UNet for 64x64 diffusion experiments.

This module keeps the architecture intentionally small so that it can
train on CPU (slowly) or Apple Metal. Cross-attention injects CLIP text
embeddings at every resolution for basic prompt conditioning.
"""

from typing import Optional

import torch
from torch import nn


def _conv(in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1) -> nn.Conv2d:
    padding = kernel_size // 2
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)


class SinusoidalTimeEmbedding(nn.Module):
    """Standard sinusoidal timestep embedding used by diffusion models."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        device = timesteps.device
        half_dim = self.dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=device)) * torch.arange(0, half_dim, device=device) / half_dim
        )
        args = timesteps[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return emb


class TimeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t_emb: torch.Tensor) -> torch.Tensor:
        return self.mlp(t_emb)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, num_groups: int = 8) -> None:
        super().__init__()
        groups = min(num_groups, in_channels)
        self.norm1 = nn.GroupNorm(groups, in_channels)
        self.act = nn.SiLU()
        self.conv1 = _conv(in_channels, out_channels)
        groups2 = min(num_groups, out_channels)
        self.norm2 = nn.GroupNorm(groups2, out_channels)
        self.conv2 = _conv(out_channels, out_channels)
        self.time_proj = nn.Linear(time_emb_dim, out_channels)
        if in_channels != out_channels:
            self.skip = _conv(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        time_term = self.time_proj(time_emb)[:, :, None, None]
        h = h + time_term
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class CrossAttentionBlock(nn.Module):
    """Projects spatial features to a sequence and applies cross-attention with text."""

    def __init__(self, dim: int, context_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.context_proj = nn.Linear(context_dim, dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.view(b, c, h * w).transpose(1, 2)
        seq = self.norm(seq)
        context_proj = self.context_proj(context)
        attn_out, _ = self.attn(seq, context_proj, context_proj)
        seq = seq + attn_out
        seq = seq + self.ff(seq)
        return seq.transpose(1, 2).view(b, c, h, w)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int, context_dim: int) -> None:
        super().__init__()
        self.res1 = ResidualBlock(in_channels, out_channels, time_dim)
        self.attn = CrossAttentionBlock(out_channels, context_dim)
        self.res2 = ResidualBlock(out_channels, out_channels, time_dim)
        self.down = _conv(out_channels, out_channels, kernel_size=3, stride=2)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res1(x, time_emb)
        x = self.attn(x, context)
        x = self.res2(x, time_emb)
        skip = x
        x = self.down(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        time_dim: int,
        context_dim: int,
    ) -> None:
        super().__init__()
        self.res1 = ResidualBlock(out_channels + skip_channels, out_channels, time_dim)
        self.attn = CrossAttentionBlock(out_channels, context_dim)
        self.res2 = ResidualBlock(out_channels, out_channels, time_dim)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            _conv(in_channels, out_channels),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor, time_emb: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            # align spatial shapes if rounding occurred
            x = torch.nn.functional.interpolate(x, size=skip.shape[-2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, time_emb)
        x = self.attn(x, context)
        x = self.res2(x, time_emb)
        return x


class TinyTextConditionedUNet(nn.Module):
    """A minimal UNet that supports 64x64 images and CLIP text conditioning."""

    def __init__(
        self,
        in_channels: int = 3,
        model_channels: int = 64,
        text_embed_dim: int = 512,
        time_embed_dim: int = 256,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_mlp = TimeMLP(time_embed_dim, time_embed_dim)

        self.init_conv = _conv(in_channels, model_channels)

        self.down1 = DownBlock(model_channels, model_channels * 2, time_embed_dim, text_embed_dim)
        self.down2 = DownBlock(model_channels * 2, model_channels * 4, time_embed_dim, text_embed_dim)

        self.mid_res1 = ResidualBlock(model_channels * 4, model_channels * 4, time_embed_dim)
        self.mid_attn = CrossAttentionBlock(model_channels * 4, text_embed_dim)
        self.mid_res2 = ResidualBlock(model_channels * 4, model_channels * 4, time_embed_dim)

        self.up1 = UpBlock(
            in_channels=model_channels * 4,
            skip_channels=model_channels * 4,
            out_channels=model_channels * 2,
            time_dim=time_embed_dim,
            context_dim=text_embed_dim,
        )
        self.up2 = UpBlock(
            in_channels=model_channels * 2,
            skip_channels=model_channels * 2,
            out_channels=model_channels,
            time_dim=time_embed_dim,
            context_dim=text_embed_dim,
        )

        self.final_block = ResidualBlock(model_channels + model_channels, model_channels, time_embed_dim)
        self.final_conv = _conv(model_channels, in_channels)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        text_embeds: torch.Tensor,
    ) -> torch.Tensor:
        if text_embeds.dim() != 3:
            raise ValueError("text_embeds must be [batch, seq_len, hidden_dim]")
        t_emb = self.time_mlp(self.time_embed(timesteps))

        x = self.init_conv(x)
        d1, skip1 = self.down1(x, t_emb, text_embeds)
        d2, skip2 = self.down2(d1, t_emb, text_embeds)

        m = self.mid_res1(d2, t_emb)
        m = self.mid_attn(m, text_embeds)
        m = self.mid_res2(m, t_emb)

        u1 = self.up1(m, skip2, t_emb, text_embeds)
        u2 = self.up2(u1, skip1, t_emb, text_embeds)

        out = self.final_block(torch.cat([u2, x], dim=1), t_emb)
        out = self.final_conv(out)
        return out


def create_model(in_channels: int = 3, base_channels: int = 64, text_embed_dim: int = 512) -> TinyTextConditionedUNet:
    """Factory helper to keep import sites clean."""

    return TinyTextConditionedUNet(
        in_channels=in_channels,
        model_channels=base_channels,
        text_embed_dim=text_embed_dim,
    )
