# VoxCPM2 sources

- `net.py`, `config.py`: the networks and configuration of OpenBMB/VoxCPM (Apache-2.0, `LICENSE-voxcpm` at the pack root) rewritten
  on plain torch: the MiniCPM-4 stack (LongRoPE, muP residual and embedding scaling when the config asks for it, grouped-query
  attention through SDPA), the local encoder, the local DiT (V2: two condition tokens) and its CFM Euler sampler with CFG-Zero*, the
  scalar quantiser and the stop head. Parameter names match the checkpoint. The KV cache is a preallocated tensor per stack.
- `vae.py`: AudioVAE V2 (causal encoder at 16 kHz, causal decoder with sample-rate conditioning at 48 kHz) from the same repository;
  the weight-normalised convolutions are folded into plain weights on load, and the decoder carries its convolution state between
  pieces for streaming (upstream's StreamingVAEDecoder, as module state).
- `loader.py`: loads a model folder; `audiovae.pth` is read with `torch.load(weights_only=True)` and must hold tensors only. The
  tokenizer is transformers' LlamaTokenizerFast on `tokenizer.json` with upstream's splitting of multi-character Chinese pieces
  (`mask_multichar_chinese_tokens`); the repository's `tokenization_voxcpm2.py` is not downloaded or run.
- `pipeline.py`: Graft's own, following upstream's `_generate_with_prompt_cache` and `_inference`: the prompt layouts (plain and
  voice design, reference clone, continuation with the transcript, both together), the patch loop, the bad-case retry, streaming,
  cancel, seeds (noise from a CPU generator).
- `nodes.py`: Graft's own (the node, the model rule).
- The `voxcpm` package is never installed (it pulls librosa, einops, pydantic, modelscope and more). Not ported: text normalisation
  (off by default upstream), the ZipEnhancer denoiser (off by default, a separate model), LoRA fine-tuning and training.
- Weights: openbmb/VoxCPM2 (Apache-2.0).
