# Sources of the ACE-Step 1.5 port

- Networks (`model.py`), sampling (`pipeline.py`), prompts and the 5 Hz LM protocol (`text.py`): ported from
  ACE-Step 1.5, https://github.com/ace-step/ACE-Step-1.5 (MIT; the model folders' code is Apache-2.0 headed), files
  `acestep/models/{turbo,base}/modeling_acestep_v15_*.py`, `acestep/models/common/*` (APG / ADG guidance, DCW),
  `acestep/constants.py` and the handler / LM code under `acestep/core` and `acestep/llm_inference.py`.
- Residual FSQ (`model.FSQ`): vector-quantize-pytorch 1.27 (MIT, https://github.com/lucidrains/vector-quantize-pytorch),
  the version upstream locks, reduced to the one quantizer the files use.
- DCW (wavelet differential correction): the paper's "double" mode with the Haar basis, written here as a one-level
  orthonormal Haar transform (upstream calls pytorch_wavelets, MIT).
- VAE: diffusers `AutoencoderOobleck` (Apache-2.0); the stable-audio-tools key names of the Comfy-Org file are mapped
  to it in `vae.py`.
- Text encoder and LM: transformers `Qwen3Model` / `Qwen3ForCausalLM` (Apache-2.0).
- `configs/*.json`: the published `config.json` files of ACE-Step 1.5 turbo, base and XL turbo, the 5 Hz LM 0.6B and
  Qwen3-Embedding-0.6B (Apache-2.0), used when a folder has no config.json of its own.
- Watermark: upstream adds none (no watermark code in the repository), so Graft adds none.
