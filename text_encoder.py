"""Helper utilities for loading a lightweight CLIP text encoder."""

from __future__ import annotations

from functools import lru_cache
from typing import Tuple

import torch
from transformers import CLIPTextModel, CLIPTokenizer

DEFAULT_MODEL_NAME = "openai/clip-vit-base-patch32"


@lru_cache(maxsize=1)
def _load_clip(model_name: str = DEFAULT_MODEL_NAME) -> tuple[CLIPTextModel, CLIPTokenizer]:
    tokenizer = CLIPTokenizer.from_pretrained(model_name)
    text_encoder = CLIPTextModel.from_pretrained(model_name)
    return text_encoder, tokenizer


def load_text_encoder(device: torch.device, model_name: str = DEFAULT_MODEL_NAME) -> tuple[CLIPTextModel, CLIPTokenizer]:
    """Returns a CLIP text encoder/tokenizer pair on the requested device."""

    text_encoder, tokenizer = _load_clip(model_name)
    text_encoder = text_encoder.to(device)
    text_encoder.eval()
    return text_encoder, tokenizer

