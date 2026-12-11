Vendored model configs and tokenizer files, so nothing is fetched at runtime and no gated
repository is needed. Each folder keeps the upstream licence next to the files it covers; `SOURCE.md`
in this folder lists where every file came from.

| Folder | Contents | Used by |
|---|---|---|
| `sdxl/unet`, `sdxl/vae`, `sdxl/scheduler` | diffusers configs of the SDXL base model | SDXL checkpoint loader, sigma-table check |
| `clip-l/` | `CLIPTextModel` config (CLIP ViT-L/14 text tower) | SDXL text encoder 1, FLUX CLIP-L |
| `clip-l/tokenizer/` | CLIP BPE vocabulary and merges (shared by CLIP-L and CLIP-G) | both CLIP encoders |
| `clip-g/` | `CLIPTextModelWithProjection` config (OpenCLIP bigG text tower) | SDXL text encoder 2 |
| `flux1-dev/`, `flux1-schnell/` | `FluxTransformer2DModel` configs (19 double + 38 single blocks, `joint_attention_dim` 4096, `pooled_projection_dim` 768) | FLUX transformer loader |
| `flux-ae/` | `AutoencoderKL` config of the 16-channel FLUX autoencoder (no quant convs) | FLUX AE decode / encode |
| `t5-xxl/` | `T5EncoderModel` config (T5 v1.1 XXL encoder) | FLUX T5 text encoder |
| `t5-xxl/tokenizer/` | T5 v1.1 SentencePiece tokenizer (`tokenizers` JSON) | FLUX T5 text encoder |

CLIP-L and CLIP-G use the same vocabulary and merges; they differ only in the padding token (CLIP-L pads
with the end token 49407, CLIP-G with token 0, `!`), which the text encoder applies itself, so one
tokenizer folder serves both.

dev and schnell differ only by `guidance_embeds` (true / false). `LICENSE-Apache-2.0.txt` is the licence text the
Apache-2.0 folders refer to.

Load configs through `leaxer_core.configs` (`config_dir`, `load_config`) rather than by path.
