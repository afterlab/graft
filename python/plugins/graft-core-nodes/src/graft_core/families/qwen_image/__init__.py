"""Qwen-Image 20B and Qwen-Image 2512: a 60-block dual-stream MMDiT over the 16-channel Wan 2.1 latent (2x2 packed),
Qwen2.5-VL-7B text conditioning and the Qwen-Image VAE.

The network is diffusers' `QwenImageTransformer2DModel` (Apache-2.0) with its attention and block loop routed through
the shared call sites (`network.py`); the sampler, latent, LoRA and VAE nodes are the shared ones
(docs/contracts/families.md).
"""
