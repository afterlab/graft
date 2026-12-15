# MiniMax H3 VAEs: sources and licence

The video VAE (`video_vae.py`), the audio VAE (`audio_vae.py`), their shared encoder and ViT decoder (`vae_parts.py`) and
the H3-Image VAE (`families/h3_image/vae.py`) are ports of diffusers 0.43.0:

- `diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py`
- `diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py`
- `diffusers/models/autoencoders/autoencoder_kl_minimax_h3_image.py`
- `diffusers/modular_pipelines/minimax_h3/{encoders,decoders,before_encoder}.py` (pixel and latent normalisation, the
  conditioning recipe, the stereo layout)

Copyright 2025-2026 The MiniMax authors and The HuggingFace Team, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0). MiniMax's own repositories were not used.

Changes from the diffusers modules: module names follow the published single-file checkpoints, so their weights load
without renaming; fused `to_qkv` (rows interleaved per head) and `ff.w1` (`[gate; value]`) are used as stored; sizes are
read from the file's shapes; the latent statistics come from the file's metadata; attention runs through Graft's
shared call site; tiling, chunking and normalisation are plain functions.

The text recipe (`families/h3/text.py`) follows `diffusers/modular_pipelines/minimax_h3/encoders.py` and
`minimax_h3_image/encoders.py`; the timestep modulation (`families/minimax_dit/adaln.py`) follows
`diffusers/models/transformers/transformer_minimax_h3.py` (`MiniMaxH3AdaLayerNormModulation`, `MiniMaxH3AdaLayerNormOut`,
the timestep embedding) and `schedulers/scheduling_minimax_h3.py` (`t = 1 - sigma`). The release's tokenizer config was
compared with the vendored Qwen3-VL tokenizer; nothing of it is vendored.

The shared DiT (`families/minimax_dit/network.py`) follows `diffusers/models/transformers/transformer_minimax_h3_image.py`
and `transformer_minimax_h3.py` with the single files' module names (fused qkv and SwiGLU rows as stored). The H3-Image
sampling, canvas, packed sequence, RoPE positions and edit presentation (`families/h3_image/{adapter,config,text}.py`)
follow `diffusers/modular_pipelines/minimax_h3_image/{before_denoise,denoise,encoders}.py`.

The H3 video-with-sound path (the DiT's audio projections in `families/minimax_dit/network.py`, the packed sequence,
RoPE positions, row timesteps, keyframe presentation and canvas in `families/h3/{adapter,config,text,nodes}.py`) follows
`diffusers/models/transformers/transformer_minimax_h3.py`, `diffusers/modular_pipelines/minimax_h3/{modular_pipeline,
before_encoder,encoders,before_denoise,denoise,decoders}.py` and `diffusers/schedulers/scheduling_minimax_h3.py` (two
schedules, shift 12 and 3); the audio key names follow `convert_minimax_h3_transformer_checkpoint_to_diffusers` in
`diffusers/loaders/single_file_utils.py`.

Ref2VA (`families/h3/ref2va.py`, the Ref2VA branch of `families/h3/adapter.py`, `encode_references` in
`families/h3/text.py`) follows `diffusers/modular_pipelines/minimax_h3/{references,before_encoder,encoders,before_denoise,
denoise}.py` (`MiniMaxH3Ref2VASetupStep`, `MiniMaxH3Ref2VATextEncoderStep`, `MiniMaxH3Ref2VAReferenceEncoderStep`,
`MiniMaxH3Ref2VAPrepareLayoutStep`, `MiniMaxH3SetTimestepsStep`); the reference rows are packed by modality instead of
by request (same positions, tags and timesteps).

No watermark: the diffusers MiniMax H3 and H3-Image pipelines apply none, so Graft adds none.
