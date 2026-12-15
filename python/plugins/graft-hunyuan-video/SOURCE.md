# Sources

- `graft_hunyuan_video/network.py`: the forward of diffusers' `HunyuanVideo15Transformer3DModel`
  (`diffusers/models/transformers/transformer_hunyuan_video15.py`, Copyright The HunyuanVideo Team and The HuggingFace Team,
  Apache-2.0), rewritten for Graft's attention call site and block loop, with the release checkpoint's module names. The name
  correspondence and the shift-first order of `final_layer.adaLN_modulation` follow diffusers' conversion script for this
  model (Apache-2.0).
- `graft_hunyuan_video/vae.py`: diffusers' `AutoencoderKLHunyuanVideo15` (`autoencoder_kl_hunyuanvideo15.py`, Apache-2.0) with
  the release's tensor names; scaling factor 1.03682 and the 256 px / 0.25 tiling defaults from the same file.
- `graft_hunyuan_video/text.py`, `config.py`, `adapter.py`, `nodes.py`: the system turn, the 108-token crop, `hidden_states[-3]`,
  the glyph-text extraction, the condition latent and mask, the image resize and the sampling table follow diffusers'
  `HunyuanVideo15Pipeline` and `HunyuanVideo15ImageToVideoPipeline` (`pipelines/hunyuan_video1_5/`, Apache-2.0) and the
  scheduler / guider configs of the hunyuanvideo-community diffusers repositories.
- `graft_hunyuan_video/sr.py` and the super-resolution parts of `adapter.py` / `nodes.py`: written from the HunyuanVideo 1.5
  technical report (sections 3.2 and 4.3, figure 3: latent upsampler, noise added to the upsampled latent, channel
  concatenation with the noise latent), the released files' tensor names and shapes, and the published model configs
  (`in_channels` 98, `use_meanflow`, the upsamplers' widths and block counts). diffusers has no super-resolution
  pipeline for this model; the sampling defaults (shift 2, CFG 1, 6 / 8 steps) are the release's published settings.
- `graft_hunyuan_video/lora.py`: the diffusers module names are those of diffusers' `HunyuanVideo15Transformer3DModel`
  (Apache-2.0); the scale-first `norm_out` order is diffusers' `AdaLayerNormContinuous`.
- The Tencent HunyuanVideo 1.5 code is not used.
