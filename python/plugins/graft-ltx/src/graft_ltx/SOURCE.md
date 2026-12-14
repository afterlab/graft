# Sources

Model code in this package is ported (rewritten, original key layouts kept) from, or built on:

- diffusers (Apache-2.0): `models/autoencoders/autoencoder_kl_ltx2.py`, `autoencoder_kl_ltx2_audio.py`,
  `ltx2_diffusion_decoder.py`, `pipelines/ltx2/vocoder.py`, `models/latent_upscaler/latent_upscaler_ltx2.py`.
- diffusers (Apache-2.0), used as a library: `models/transformers/transformer_ltx2.py` (`LTX2VideoTransformer3DModel`, its
  rotary embeddings and attention modules; the attention processor here is a rewrite on Graft's attention call site) and
  `models/condition_embedders/condition_embedder_ltx2.py` (`LTX2ConnectorTransformer1d`). Followed for behaviour:
  `pipelines/ltx2/pipeline_ltx2.py`, `pipeline_ltx2_condition.py`, `pipeline_ltx2_ic_lora.py` (text features, frame and
  reference conditions, the distilled sigmas, the stage-2 sigmas), `guiders/ltx2_guidance.py` (CFG, STG, modality guidance).
- diffusers (Apache-2.0): `pipelines/ltx2/duration_head.py` (`LTX2DurationHead`, ported in `duration.py`).
- diffusers (Apache-2.0): `pipelines/ltx2/pipeline_ltx2_dfr.py` (`prepare_latents`, `denoise`, `rebuild_epilogue_keyframes`) and
  `pipeline_ltx2_dfr_temporal_refine.py` (the round, `_audio_window_for_tile`), ported in `dfr.py` with the ancestral step of
  `schedulers/scheduling_ltx_euler_ancestral_rf.py`; `pipelines/ltx2/dfr_layout.py` (segment grid, seam and epilogue tiles,
  token plans) used as a library.
- Lightricks LTX-2 reference code (Apache-2.0) for the original single-file key layouts.

The weights are under the LTX-2.x Community License; they are never bundled.
