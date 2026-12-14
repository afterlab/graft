"""Qwen-Image 2.1 (base and Turbo): a single-stream block-causal DiT over a 64-channel, 16x latent, Qwen3-VL-8B text
conditioning and the RGBA Qwen-Image 2.1 VAE.

The network is ported from diffusers' `transformer_qwenimage21.py` (Apache-2.0, configs/qwen_image21/SOURCE.md); the
sampler, latent, LoRA and VAE nodes are the shared ones (docs/contracts/families.md).
"""
