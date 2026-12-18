# MiniMax Music 3: sources and licences

The language models (`lm.py`), the flow transformer and condition encoder (`dit.py`), the Flow-VAE decoder
(`vocoder.py`), the prompt contract and sampling rules (`protocol.py`) and the generation loop, chunked flow matching
and stitching (`pipeline.py`) are ports of the MiniMax Music 3 support in huggingface/diffusers 0.43.0:

- `src/diffusers/models/transformers/transformer_minimax_music3.py`
- `src/diffusers/models/transformers/minimax_music3_rvq_depth_decoder.py`
- `src/diffusers/models/condition_embedders/condition_embedder_minimax_music3.py`
- `src/diffusers/models/autoencoders/minimax_music3_vocoder.py`
- `src/diffusers/modular_pipelines/minimax_music3/` (`encoders.py`, `before_denoise.py`, `denoise.py`, `decoders.py`)

Copyright 2026 The MiniMax Team and The HuggingFace Team, licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0). The global language model follows the Qwen3 decoder layout of
huggingface/transformers (Apache-2.0); the transformers classes are not used.

Configuration values (layer counts, widths, sampling rates, the scheduler's inverted linear sigmas) come from the
`config.json` files of the MiniMaxAI/MiniMax-Music3 model repository. Its inference scripts, the original
MiniMax repositories' code and other implementations were not used.

The model weights are licensed separately by MiniMax (the "MiniMax-Music3 Community License", with attribution and
revenue terms for commercial use; a repackaged copy may show a different licence tag, the official licence file
applies). Graft does not ship them.

Changes from upstream:

- Names follow the single-file repack (`text_encoders/`, `diffusion_models/`, `vae/`): fused `qkv_proj` / `gate_up_proj`
  and `to_qkv`, the text and code embedding tables apart and a head over audio_end plus the 16,384 semantic codes; the
  full text encoder and the diffusers names are converted to them at load. The pruned head's logits are laid out over
  the released 200,000-token vocabulary before sampling, so the same CPU seed draws the same codes as upstream.
- An append-only key/value cache for the conditional and unconditional rows in place of transformers' generation
  cache; attention through Graft's shared call site.
- The flow windows' latents are cut at upstream's crop points and joined into one latent (instead of vocoding each window
  and cutting the waveforms); the decoder runs in halo tiles. Both give upstream's waveform (the windows agree over the
  cut and the decoder's receptive field is about 10 latent frames).
- The conditional and unconditional transformer passes run as one batch of two.
- The tokenizer is a byte-level BPE over the file's `tokenizer.json` (no tokenizer package).
- No watermark upstream; none added.
