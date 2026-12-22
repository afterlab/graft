# Kandinsky ImageSR 2.0: source and licence

Ported from the official release, kandinskylab/kandinsky-image-sr (https://github.com/kandinskylab/kandinsky-image-sr),
MIT License, Copyright (c) 2026 kandinskylab and gen-ai-team; its transformer is built from the Kandinsky 5 blocks of diffusers
(https://github.com/huggingface/diffusers, `models/transformers/transformer_kandinsky.py`), Apache License 2.0, Copyright
(c) 2025 The Kandinsky Team and The HuggingFace Team.

| Graft file | Official source |
| --- | --- |
| `network.py` | `src/kandinsky_image_sr/baked_transformer.py`, `fast.py` (`predict`, `_rope`, `_rotate`), diffusers `Kandinsky5VisualEmbeddings`, `Kandinsky5RoPE3D`, `Kandinsky5Attention`, `Kandinsky5FeedForward`, `Kandinsky5OutLayer` |
| `neighborhood.py` | `fast.py` (`neighborhood`, `neighborhood_sdpa`) |
| `pipeline.py` | `pipeline.py` (`KandinskyImageSRPipeline.__call__`, `_predict_latents`, `_encode`, `_decode`), `tiling.py`, `fast.py` (`run_flash`, `vae_grid`, `vae_pass`, `wavelet`) |
| `config.py` | `pipeline.py` (`CREATIVITY_TIMESTEPS`, `LEGACY_X1_CREATIVITY_TIMESTEPS`), the bundles' `model_index.json` and `transformer/config.json` |

Changes against the release:

- One forward for both models, the release's single-image path (`fast.predict`): the residual stream in float32, projections in
  the compute dtype under autocast. The release's regular 2.0 path keeps the stream in bf16; the two differ by rounding.
- Flash's neighbourhood attention: NATTEN's `na2d` is replaced by PyTorch's compiled flex attention with a block mask of the same
  rule (the tokens reordered into 8 x 16 tiles), called with a fixed number of heads so that it compiles once; elsewhere the
  release's blocked SDPA fallback, through Graft's attention call.
- The Triton kernels (`_fused.py`), TAEF1, compiled VAE and DiT, two-card tile parallelism and quantised weights (GGUF, ConvRot,
  TorchAO) are not ported.
- The VAE is Graft's FLUX.1 autoencoder (`ae.safetensors`, the same weights as the bundles' `vae/`), called through the core VAE
  registry; its latents are shifted back to the release's scaling (mean x 0.3611, no shift).
- Pictures arrive as Graft images (already sRGB); the release's ICC handling is the loader's job.

Weights: kandinskylab/Kandinsky-ImageSR-2.0 and kandinskylab/Kandinsky-ImageSR-2.0-Flash (MIT), `model_index.json` and
`transformer/`; the VAE folder is not fetched.
