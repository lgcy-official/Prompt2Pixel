"""Sampling script to generate images from a text prompt using the tiny UNet."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from diffusion import DiffusionConfig
from models import create_model
from text_encoder import load_text_encoder


def sample(args: argparse.Namespace) -> None:
    device = torch.device("mps" if torch.backends.mps.is_available() and not args.cpu else "cpu")
    print(f"Using device: {device}")

    model = create_model()
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()

    text_encoder, tokenizer = load_text_encoder(device)
    encoded = tokenizer([args.prompt], padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt")
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        text_embeddings = text_encoder(**encoded).last_hidden_state

    scheduler = DiffusionConfig(num_steps=args.num_steps).make_scheduler(device)

    with torch.no_grad():
        samples = scheduler.p_sample_loop(
            model,
            text_embeddings=text_embeddings,
            shape=(1, 3, args.image_size, args.image_size),
            guidance_scale=args.guidance_scale,
        )

    image = (samples.clamp(-1, 1) + 1) / 2
    image = image[0].permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype("uint8")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out_path)
    print(f"Saved image to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample from tiny text-to-image diffusion")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--prompt", type=str, default="a cute animal")
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--output", type=str, default="samples/sample.png")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if Metal is available")
    return parser.parse_args()


if __name__ == "__main__":
    sample(parse_args())

