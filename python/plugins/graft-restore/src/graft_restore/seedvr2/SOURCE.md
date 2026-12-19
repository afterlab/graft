# SeedVR2: source and licence

Ported from the official SeedVR repository, ByteDance-Seed/SeedVR (https://github.com/ByteDance-Seed/SeedVR),
Apache License 2.0, Copyright (c) 2025 Bytedance Ltd. and/or its affiliates. The VAE blocks there are modified from
diffusers (Apache-2.0, Copyright (c) 2023 HuggingFace Team).

| Graft file | Official source |
| --- | --- |
| `dit.py` | `models/dit_v2/{nadit,nablocks/mmsr_block,nablocks/attention/mmattn,mm,modulation,mlp,rope,window,embedding,patch/patch_v1}.py` (3B), `models/dit/{nadit,nablocks/mmsr_block,blocks/mmdit_window_block,rope}.py` (7B) |
| `vae.py` | `models/video_vae_v3/modules/{attn_video_vae,causal_inflation_lib}.py` |
| `pipeline.py` | `projects/inference_seedvr2_3b.py`, `projects/video_diffusion_sr/infer.py`, `common/diffusion/` (lerp schedule, Euler sampler, uniform trailing timesteps), `data/image/transforms/area_resize.py` |
| `config.py` | `configs_3b/main.yaml`, `configs_7b/main.yaml`, `models/video_vae_v3/s8_c16_t4_inflation_sd3.yaml` |

Changes against the release:

- flash-attn's varlen call is replaced by Graft's attention call (SDPA) on windows batched by size; apex's fused norms by
  float32 RMSNorm; the rotary tables are computed per window instead of sliced from 1024 x 128 x 128 tables
  (rotary-embedding-torch 0.5.3 semantics, language frequencies for the 3B, pixel frequencies for the 7B). Rotary
  frequencies saved in checkpoints are not read (fp8 files store them rounded).
- The 3B's output modulation reads the blocks' cached "attn" chunk of the timestep embedding, which is what the release
  computes through its shared cache.
- Frames are padded to a multiple of 16 (edges replicated) and the result cropped back, instead of cropping the input.
- The wavelet colour fix is written from its description (dilated 3 x 3 binomial blurs at radius 1 to 16; the output's
  high frequencies over the input's low ones). The release's file for it is not in the repository.
- The VAE's convolutions run over bands of rows (the release's `conv_max_mem`, exact), its carried frames are copies, the
  first chunk is one frame, and the networks are on the card one at a time.
- Optional spatial tiling of the VAE (overlapping tiles, linear blends) and temporal batches of frames with cross-faded
  overlaps for long clips; both off for frames and clips within their limits.

Weights: the repackaged single files at Comfy-Org/SeedVR2 (Apache-2.0, of ByteDance-Seed/SeedVR2-3B and -7B), which add
the release's text embeddings (`pos_emb.pt`, `neg_emb.pt`) as `positive_conditioning` / `negative_conditioning`.
