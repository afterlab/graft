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
- The Tencent HunyuanVideo 1.5 code is not used.
