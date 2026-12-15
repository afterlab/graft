# Sources of the Stable Audio 3 port

- Network (`dit.py`), autoencoder (`same.py`, `blocks.py`), conditioning and sampling (`pipeline.py`): re-expressed from
  Stability-AI/stable-audio-3 (MIT), `models/{dit,transformer,autoencoders,bottleneck,pretransforms,conditioners}.py`. Tensor names are
  the checkpoint's. Attention is torch's `scaled_dot_product_attention`, with no flash-attention path.
- Checked on tiny random weights against diffusers' `StableAudio3DiTModel` (Apache-2.0; differential attention, adaLN, memory
  tokens, partial rotary, the local-additive path: identical output) and against the reference SAME code of ComfyUI's
  `vae_sa3.py` (small and large layouts, encoder and decoder: float rounding, mask noise off).
- Schedule and samplers: diffusers' `StableAudio3Pipeline` (log-SNR warped sigmas from -6.2 to 2.0; the ping-pong step of
  `FlowMatchEulerDiscreteScheduler(stochastic_sampling=True)` for the distilled models, Euler with classifier-free guidance for
  the base models).
- Text encoder: transformers' `T5GemmaEncoderModel` through `graft_core.text.encoders.t5gemma` (T3); `dit.Network.context`
  replaces the unused text positions with the checkpoint's learned padding embedding, as diffusers does.
- Multi-region inpaint is not ported (the owner's no-inpainting decision; one region per Generate node).
