"""FLUX.1 dev / schnell: transformer loading (fp8, bf16, GGUF), CLIP-L + T5-XXL text encoders (fp16,
fp8, GGUF kept quantised), the 16-channel autoencoder and flow-matching sampling with the
resolution-dependent shift.

Modules: `transformer` (single-file transformers), `t5` (T5-XXL encoder incl. the llama.cpp GGUF key
map), `text` (tokenisation and the FLUX text conditioning), `ae` (autoencoder), `sampling` (flow
schedule, latent packing, denoiser, Euler).
"""
