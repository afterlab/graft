"""Krea 2 (Turbo and Raw): a single-stream MMDiT over the 16-channel Qwen-Image latent packed 2x2, conditioned by a stack
of 12 Qwen3-VL-4B hidden states that a small text-fusion transformer collapses.

The network is ported from diffusers' `transformer_krea2.py` (Apache-2.0, Krea AI and The HuggingFace Team; SOURCE.md) and
keeps the original krea-ai/krea-2 module names, which the released single files and LoRAs use. Sampling, latents,
LoRA and the VAE are the shared nodes (docs/contracts/families.md).
"""
