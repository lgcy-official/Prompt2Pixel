# Prompt2Pixel · Tiny Text-to-Image Diffusion on CPU

[![Made for CPU](https://img.shields.io/badge/device-CPU%20friendly-blue)](#) [![Tiny Diffusion](https://img.shields.io/badge/model-UNet%2064%C3%9764-green)](#) [![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](#)

```
╔════════════════════════════════════╗
║ Prompt2Pixel – teachable diffusion ║
╚════════════════════════════════════╝
```

Educational, minimal text-to-image diffusion that you can *actually* run on an Intel MacBook. Everything is sized for 64×64 experiments, favors CPU/MPS backends, and shows how UNet + CLIP + DDPM fit together without needing a GPU cluster.

## Repo Map

| File | Purpose |
| --- | --- |
| `models.py` | Tiny text-conditioned UNet with sinusoidal time embeddings + cross-attention. |
| `diffusion.py` | Linear beta noise scheduler, forward diffusion helper, minimalist DDPM sampler (CFG-ready). |
| `text_encoder.py` | Loads the `openai/clip-vit-base-patch32` text encoder + tokenizer once and reuses it. |
| `train.py` | CIFAR-10 training script with prompt overrides, label-prompts, gradient clipping, checkpoints. |
| `sample.py` | Sampling CLI: load checkpoint, encode prompt, run reverse diffusion, save PNGs. |
| `requirements.txt` | Dependency pins tested on Python 3.11 + torch 2.2.2 CPU wheels. |

## Environment Setup (Intel macOS or CPU Linux)

> **Python**: stick to 3.10 or 3.11. PyTorch wheels for 3.13 don’t exist yet.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Recommended versions (already in `requirements.txt`):

| Package | Version | Notes |
| --- | --- | --- |
| `torch` / `torchvision` | 2.2.2 / 0.17.2 (CPU) | Install from PyPI; play nice with NumPy 1.26. |
| `diffusers` | 0.23.0 | Still supports torch 2.2.x and CLIP text encoders. |
| `huggingface_hub` | 1.4.1 or 0.19.4 | Needed for CLIP + model downloads; keep ≥0.19 for Transformers 4.38. |
| `transformers` | 4.38.0 | Provides CLIP text encoder. |

Optional CPU boosts:

```bash
pip install intel-extension-for-pytorch
export MKL_DEBUG_CPU_TYPE=5          # unlock MKL paths on some Macs
export PYTORCH_ENABLE_MPS_FALLBACK=1 # auto-fallback to CPU if MPS unavailable
```

## Quick Start

1. **Train (CIFAR-10 download happens automatically).** This run takes ~15–20 minutes on a quad-core Intel i7 for 200 steps.

   ```bash
   python train.py --max-steps 200 --batch-size 4 \
     --prompt "a watercolor frog" --save-every 50 --output-dir outputs
   ```

   Sample log:

   ```
   epoch=0 step=0 loss=1.0948
   ...
   Saved checkpoint to outputs/checkpoint_150.pt
   Reached max steps; stopping training early.
   ```

2. **Sample from a checkpoint.** Replace the checkpoint file with the one you actually have.

   ```bash
   python sample.py --checkpoint outputs/checkpoint_150.pt \
     --prompt "a watercolor frog" --guidance-scale 5.0 \
     --image-size 64 --output samples/frog.png
   ```

3. **View results.** Each 64×64 PNG arrives in `samples/`. Expect fuzzy blobs for tiny runs; increase steps or training time for better fidelity.

## Control the Prompts

- `--prompt "..."` injects the same text into every batch.
- `--use-label-prompts` swaps prompts for CIFAR-10 class phrases (`"a photo of a frog"`, etc.).
- `--guidance-scale` in `sample.py` increases prompt adherence (4–7 works well; higher = slower & more contrasty).

## CPU Survival Tips

- Reduce `--num-steps` (training) or sampling steps for fast iterations.
- Lower `--batch-size` to 2 if your RAM < 16 GB.
- `--compile` attempts `torch.compile` (PyTorch ≥2.0); it can shave ~10% off runtime on some CPUs.
- Use `torch.set_num_threads(k)` inside the scripts if you want to pin CPU usage (quick hack: set env `OMP_NUM_THREADS` before running).

## Scaling Up Later

1. **Higher resolution** – bump `model_channels` in `models.py` (e.g., 128) and train longer (≥2k steps). You’ll need a GPU or patient CPU.
2. **Different data** – edit `build_dataloader` in `train.py` to point at your image folder (any dataset returning tensors in [-1,1]).
3. **Scheduler swaps** – the `DiffusionConfig.make_diffusers_scheduler()` helper can wrap official Diffusers schedulers (PNDM, DDIM) when the library is installed.
4. **Cloud training** – run `train.py` on a GPU VM, sync checkpoints back, and keep using the lightweight `sample.py` locally.

## Troubleshooting

| Issue | Fix |
| --- | --- |
| `No matching distribution for torch>=2.4` | Use Python 3.11 + torch 2.2.2 CPU wheels; stick with Diffusers ≤0.25. |
| `torch.xpu` or `cached_download` import errors | Keep `diffusers==0.23.0`, `huggingface_hub>=0.19`, `transformers==4.38`. |
| `GroupNorm` channel mismatch | Already handled in `models.py`; if you tweak channels ensure `num_groups <= channels`. |
| Slow training | Lower steps, reduce batch size, close Chrome tabs, or upgrade to a GPU. |
| Tokenizer download failures | Set `HF_HOME` to a writable directory or run `huggingface-cli download` beforehand. |

## Sample Command Cheatsheet

```bash
# CPU-only sanity run
python train.py --max-steps 200 --batch-size 2 --prompt "a lava lamp"

# Label-aware prompts
python train.py --max-steps 500 --use-label-prompts --save-every 100

# Sampling multiple prompts
for prompt in "a robot" "a blue castle"; do
  python sample.py --checkpoint outputs/checkpoint_150.pt \
    --prompt "$prompt" --output samples/${prompt// /_}.png
done
```

## License

MIT – enjoy exploring text-to-image diffusion without renting a GPU farm. If you make something neat, drop an issue or PR! 🚀
