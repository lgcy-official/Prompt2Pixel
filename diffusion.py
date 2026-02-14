"""Diffusion utilities: forward noise process and simple DDPM sampler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
try:
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
except Exception:  # pragma: no cover - diffusers optional at runtime
    DDPMScheduler = None


def _to_tensor(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return torch.tensor(value, device=device)


@dataclass
class DiffusionConfig:
    num_steps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    prediction_type: str = "epsilon"  # predict noise by default

    def make_scheduler(self, device: torch.device) -> "NoiseScheduler":
        return NoiseScheduler(self, device=device)

    def make_diffusers_scheduler(self):
        """Return a diffusers scheduler if the library is available."""
        if DDPMScheduler is None:
            raise ImportError(
                "diffusers is not installed or incompatible with this environment. "
                "Install a matching version to enable this helper."
            )
        return DDPMScheduler(
            num_train_timesteps=self.num_steps,
            beta_start=self.beta_start,
            beta_end=self.beta_end,
            beta_schedule="linear",
            prediction_type=self.prediction_type,
        )


class NoiseScheduler:
    """Minimal beta/alpha schedule used for both training and sampling."""

    def __init__(self, config: DiffusionConfig, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.betas = torch.linspace(config.beta_start, config.beta_end, config.num_steps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.one_over_sqrt_alphas = torch.sqrt(1.0 / self.alphas)

    def sample_timesteps(self, batch_size: int) -> torch.Tensor:
        return torch.randint(0, self.config.num_steps, (batch_size,), device=self.device)

    def add_noise(self, x0: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = self.sqrt_alphas_cumprod[timesteps][:, None, None, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[timesteps][:, None, None, None]
        return sqrt_alpha * x0 + sqrt_one_minus * noise

    def step(self, model_output: torch.Tensor, timestep: int, sample: torch.Tensor) -> torch.Tensor:
        beta = self.betas[timestep]
        alpha = self.alphas[timestep]
        alpha_bar = self.alphas_cumprod[timestep]
        alpha_bar_prev = self.alphas_cumprod[timestep - 1] if timestep > 0 else torch.tensor(1.0, device=sample.device)

        if self.config.prediction_type == "epsilon":
            # Convert predicted noise to x0 estimate.
            pred_x0 = (
                sample - self.sqrt_one_minus_alphas_cumprod[timestep] * model_output
            ) / torch.sqrt(alpha_bar)
        else:
            pred_x0 = model_output

        coef = (1 - alpha) / torch.sqrt(1 - alpha_bar)
        mean = (sample - coef * model_output) / torch.sqrt(alpha)

        if timestep == 0:
            return mean

        variance = beta * (1 - alpha_bar_prev) / (1 - alpha_bar)
        noise = torch.randn_like(sample)
        return mean + torch.sqrt(variance) * noise

    def p_sample_loop(
        self,
        model,
        text_embeddings: torch.Tensor,
        shape: tuple[int, int, int, int],
        guidance_scale: float = 5.0,
        classifier_free_embeddings: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = self.device
        img = torch.randn(shape, device=device)
        for t in reversed(range(self.config.num_steps)):
            timesteps = torch.full((shape[0],), t, device=device, dtype=torch.long)
            noise_pred = model(img, timesteps, text_embeddings)
            if guidance_scale != 1.0 and classifier_free_embeddings is not None:
                # CFG: use conditioned/unconditioned pairs
                noise_cond = noise_pred
                noise_uncond = model(img, timesteps, classifier_free_embeddings)
                noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            img = self.step(noise_pred, t, img)
        return img


def forward_diffusion_sample(
    scheduler: NoiseScheduler,
    x0: torch.Tensor,
    timesteps: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Adds noise to clean images for the chosen timesteps."""

    if noise is None:
        noise = torch.randn_like(x0)
    noisy = scheduler.add_noise(x0, noise, timesteps)
    return noisy, noise


def cpu_friendly_compile(model: torch.nn.Module) -> torch.nn.Module:
    """Try torch.compile on CPU; fall back to eager if unsupported."""

    try:
        return torch.compile(model, backend="inductor")  # type: ignore[attr-defined]
    except Exception:
        return model
