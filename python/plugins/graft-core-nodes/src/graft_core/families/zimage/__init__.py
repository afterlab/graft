"""Z-Image (Tongyi-MAI): Turbo and Base, the 6B single-stream DiT (S3-DiT) with a Qwen3-4B text encoder and the FLUX.1
autoencoder.

The network is written here from the Apache-2.0 reference (Tongyi-MAI/Z-Image and diffusers' `transformer_z_image.py`) with
the original single-file key names (fused `attention.qkv`, `attention.out`), so the released files (bf16, int8 / ConvRot,
nvfp4, GGUF) load as they are; files in diffusers naming are converted on load. Text conditioning is a decoder-LLM recipe on
the shared text runtime (`LoadTextEncoder`), sampling, latents, LoRA and the VAE are the shared nodes
(docs/contracts/families.md).
"""
