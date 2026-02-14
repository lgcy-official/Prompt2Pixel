"""Minimal training loop for educational text-to-image diffusion on CPU.

The goal is to demonstrate how UNet + text encoder + noise schedule fit
into a training script. It is intentionally simplified and optimized for
small experiments (64x64) with CIFAR-10 style datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from diffusion import DiffusionConfig, forward_diffusion_sample
from models import create_model
from text_encoder import load_text_encoder


# -----------------------------------------------------------------------------
# Dataset helpers
# -----------------------------------------------------------------------------


def build_dataloader(data_root: str, batch_size: int, image_size: int, num_workers: int) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    dataset = datasets.CIFAR10(root=data_root, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------


LABEL_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def labels_to_prompts(labels: torch.Tensor) -> list[str]:
    return [f"a photo of a {LABEL_NAMES[label]}" for label in labels.tolist()]


def train(args: argparse.Namespace) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    dataloader = build_dataloader(args.data_root, args.batch_size, args.image_size, args.num_workers)

    text_encoder, tokenizer = load_text_encoder(device)
    model = create_model(text_embed_dim=text_encoder.config.hidden_size)
    model.to(device)

    if args.compile:
        from diffusion import cpu_friendly_compile

        model = cpu_friendly_compile(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    scheduler = DiffusionConfig(num_steps=args.num_steps).make_scheduler(device)
    model.train()

    global_step = 0
    for epoch in range(args.epochs):
        for images, labels in dataloader:
            images = images.to(device)
            batch_size = images.shape[0]
            timesteps = scheduler.sample_timesteps(batch_size)
            noise = torch.randn_like(images)
            noisy_images, noise = forward_diffusion_sample(scheduler, images, timesteps, noise)

            if args.use_label_prompts:
                prompts = labels_to_prompts(labels)
            else:
                prompts = [args.prompt] * batch_size
            encoded = tokenizer(prompts, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt")
            encoded = {k: v.to(device) for k, v in encoded.items()}
            with torch.no_grad():
                text_embeddings = text_encoder(**encoded).last_hidden_state

            pred_noise = model(noisy_images, timesteps, text_embeddings)
            loss = nn.functional.mse_loss(pred_noise, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if global_step % args.log_every == 0:
                print(f"epoch={epoch} step={global_step} loss={loss.item():.4f}")

            if global_step % args.save_every == 0 and global_step > 0:
                ckpt_path = Path(args.output_dir) / f"checkpoint_{global_step}.pt"
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": global_step,
                }, ckpt_path)
                print(f"Saved checkpoint to {ckpt_path}")

            global_step += 1
            if global_step >= args.max_steps:
                print("Reached max steps; stopping training early.")
                return


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tiny text-conditioned diffusion on CIFAR-10")
    parser.add_argument("--data-root", type=str, default="./data", help="Path to CIFAR-10")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Where to save checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--prompt", type=str, default="a cute animal", help="Prompt to condition during training")
    parser.add_argument("--use-label-prompts", action="store_true", help="Replace --prompt with CIFAR-10 class descriptions")
    parser.add_argument("--compile", action="store_true", help="Try torch.compile for CPU speedup")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if Metal is available")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
