# Kandinsky 6.0 VSR 2.0: source and licence

Ported from diffusers (https://github.com/huggingface/diffusers, 0.43.0, the version Graft locks), Apache License 2.0,
Copyright (c) 2025-2026 The Kandinsky Team and The HuggingFace Team; its pi-Flow scheduler is after Lakonik/LakonLab
(https://github.com/Lakonik/LakonLab, the pi-Flow paper's reference code). The weights are kandinskylab's, MIT
(kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers and the `vae/` folder of
kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF).

| Graft file | Source in diffusers |
| --- | --- |
| `dit.py` | `models/transformers/transformer_kandinsky6_sr.py` (`Kandinsky6SRTransformer3DModel` and its blocks, embeddings, RoPE, `_local_patch` / `_local_merge`) |
| `nabla.py` | the same file (`nabla_block_mask`, `sliding_tile_mask`, `Kandinsky6SRAttnProcessor`) |
| `kvae.py` | `models/autoencoders/autoencoder_kandinsky6_sr.py` (`Kandinsky6SRVAE`, its causal convolutions and caches) |
| `upscaler.py` | `models/latent_upscaler/latent_upscaler_kandinsky6_sr.py` (`Kandinsky6SRLatentUpscalerBank`) |
| `piflow.py` | `schedulers/scheduling_piflow.py` (`PiflowScheduler`, `DXPolicy`, `policy_rollout_fm`) |
| `pipeline.py` | `pipelines/kandinsky6/pipeline_kandinsky6_sr.py` (`Kandinsky6SRPipeline.__call__`, `_tile_positions`, `_hann_window_2d`) |
| `config.py` | the bundle's `transformer/config.json` (the release's own format), `scheduler/scheduler_config.json`, `vae/config.json` |

Changes against diffusers:

- Nabla attention: the same per-head block mask (top 80 % of the block-averaged attention, joined with the sliding-tile
  prior) through PyTorch's compiled flex attention with 64 x 64 kernel tiles, compiled once for all token counts; elsewhere
  a dense boolean mask over a few query blocks at a time through SDPA. diffusers runs flex attention uncompiled unless the
  transformer is compiled, and uncompiled flex attention ignores the blocks of a mask without a mask_mod (it attends to
  every key): Graft's results are always those of the compiled, sparse attention, the release's documented way.
- The whole transformer is not compiled (the release's README asks for `torch.compile` with max_autotune).
- The KVAE encodes 8 frames and decodes 4 frames per causal segment instead of 16: the causal caches make the result the same
  (tested), and a tile's decode needs far less memory.
- The x2 latent upscaler's unused backbone and both models' `mid_output_head` are not built or loaded (diffusers loads them
  and never runs them; the release's GGUF loader drops them too).
- A clip of any length runs in windows of at most 121 frames, each padded to 1 + 4k frames, cross-faded; a frame of any size
  is padded to whole latent pixels and at least one tile and cut back (diffusers resizes it to a multiple of 16 and needs
  1 + 4k frames); x2.25 pre-upscales by exactly 1.125.
- The transformer's norm scales stay float32 as the file stores them (diffusers casts them to the compute dtype).
- Pictures arrive as Graft video frames; the release's VideoProcessor is not used (the same [-1, 1] range, then the KVAE's
  pixels / 128 - 1).
