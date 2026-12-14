# Qwen-Image 2.1 sources

- Network: diffusers 0.43 `models/transformers/transformer_qwenimage21.py` (Apache-2.0, Copyright 2026 Qwen-Image Team and
  The HuggingFace Team). `network.py` imports its leaf modules (rotary embedding, time and text projections, final norm,
  token metadata) and re-implements the attention, block and model forward to call Graft's attention call site, the
  patch points and the prefix KV cache, with the SwiGLU gate and up projections fused as the single-file release stores
  them (diffusers' single-file converter splits `img_mlp.gate_up` gate rows first).
- Text conditioning, latent packing, schedules: diffusers `pipelines/qwenimage21/pipeline_qwenimage21.py` and
  `modular_pipelines/qwenimage21` (Apache-2.0). The official repository ships no model code; its prompt rewriter is under
  a research licence and is not used.
- Numbers (`config.py`): the `transformer/config.json`, `scheduler/scheduler_config.json` and `model_index.json` of the
  base and Turbo releases on the Hugging Face hub (Qwen/Qwen-Image-2.1, Qwen/Qwen-Image-2.1-Turbo). No file is vendored.
- Watermark: the reference pipeline applies none, so Graft adds none.
