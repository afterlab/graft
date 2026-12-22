"""Ideogram 4.6 dev: a single-stream flow DiT over Qwen3-VL-8B text features (13 layers), reference latents and the
FLUX.2 VAE's latent in Ideogram's own statistics; the magic prompt (a LoRA on the same Qwen3-VL), the JSON caption and
snapback for edits.

The network is ported from diffusers' `transformer_ideogram4_6.py` (Apache-2.0, SOURCE.md); the sampler, latent, LoRA and
VAE nodes are the shared ones (docs/contracts/families.md). The weights are under the Ideogram 4.6 Non-Commercial License (free to use below 1 million USD yearly revenue, a licence from Ideogram above it).
"""
