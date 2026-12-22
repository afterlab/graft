# Sources

SANA-Video 2.5 is adapted from NVlabs/Sana at commit `edd85c306b0ed33615e83069bc57dfa016b801da` (Copyright 2024-2026 NVIDIA
CORPORATION & AFFILIATES, Apache-2.0).

- `linear_attn.py`, `network.py`: the video stream of `diffusion/model/nets/sana_video25.py` and the blocks it builds on
  (`sana_video2_blocks.py`, `sana_blocks.py`, `norms.py`): the gated linear and softmax attentions (3 linear : 1 softmax), the
  SwiGLU feed-forward, the 3-D rotary embedding, the caption embedder and the Attention Residuals (block size 8), rewritten without
  timm and the training paths. The state-dict names are the release's.
- `audio.py`, `av_cross.py`: the audio stream (`AudioTransformer` in `sana_video25.py`) and its cross-attention with the video in every
  layer pair, with rotary positions in seconds and per-head gates.
- `sampler.py`: the base model's two-part guidance of `diffusion/scheduler/sana_video25_sampler.py` (`sample_av`): video CFG 3 above sigma
  0.85 and the given scale below, in [0.5, 1], rescaled at 0.7; audio CFG 7 in [0.3, 1]. Its stochastic update is core's
  `flow_renoise` sampler, its sigma grids core's `uniform` and `sana_video25_fewstep` schedulers (`graft_core.sampling`), from the
  same file (`sample_av_fewstep`, `FEWSTEP_VIDEO_SIGMAS`, `fewstep_video_shift`).
- `text.py`: the prompt template, the six hidden layers 6, 12, ..., 36 and the 1024-token limit of `diffusion/model/qwen/qwen3_vl_text.py` (`Qwen3VLTextEncoder`).
- `prompt.py`: the three sections, the shot and dialogue wording and the rewriter's instruction and example
  (`diffusion/utils/av_prompt.py`: `format_av_prompt`, `REWRITE_SYSTEM_PROMPT` and its example), copied as released; the rewrite call
  follows `inference_video_scripts/inference_sana_video25.py`.
- `loaders.py`: the single-file layout and the few-step model's timestep-delta embedders (`enable_fewstep`). The comfy_quant repacks
  (StudioYebisu-ship-it/SANA-Video-2.5-FineQuant-ComfyUI) are read by core's quantized-weight reader.
- `tests/sana25_release.py`: the release's network and sampler code vendored for the equality tests (Apache-2.0 header kept).
