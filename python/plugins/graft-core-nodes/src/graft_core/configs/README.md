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
| `qwen-tokenizer/` | byte-level BPE vocabulary and merges shared by Qwen3, Qwen3-VL and Qwen2.5-VL | text runtime tokenizers |
| `qwen3/`, `qwen3-vl/`, `qwen2.5-vl/` | release configs (language-model settings: RoPE base and sections, norm epsilon) and `tokenizer_config.json` (each family's added tokens and chat template) | decoder-LLM text encoders (`graft_core.text`) |
| `qwen3.5/` | Qwen3.5 release config and its own tokenizer (`tokenizer/`: vocabulary, merges, added tokens, chat template) | Qwen3.5 text encoders |
| `qwen4/` | Qwen4-35B-A3B's architecture (its tokenizer and picture processor are Qwen3.5's) | the assistant's Qwen4 |
| `qwen3-vl/`, `qwen2.5-vl/`, `qwen3.5/` (`preprocessor_config.json`, `video_preprocessor_config.json`) | the releases' image and video processor settings (patch, merge, temporal patch, pixel bounds, normalisation) | VL picture and video inputs (`graft_core.text.vision`) |
| `clip-vit-h/` | `CLIPVisionModelWithProjection` config and image processor (OpenCLIP ViT-H/14, 224 px) | Wan image-to-video image encoder |
| `siglip/`, `siglip2/` | SigLIP so400m-patch14-384 and SigLIP2 so400m-patch16-naflex configs and image processors | SigLIP image encoders (HunyuanVideo I2V, Redux, Z-Image Omni) |
| `umt5/tokenizer/` | umT5 SentencePiece model (256,000 pieces) and its tokenizer config | umT5 text encoders (Wan) |

CLIP-L and CLIP-G use the same vocabulary and merges; they differ only in the padding token (CLIP-L pads
with the end token 49407, CLIP-G with token 0, `!`), which the text encoder applies itself, so one
tokenizer folder serves both.

dev and schnell differ only by `guidance_embeds` (true / false). `LICENSE-Apache-2.0.txt` is the licence text the
Apache-2.0 folders refer to.

The decoder-LLM configs give only what a header cannot: sizes (layers, widths, heads) come from the weights file,
so one config serves every size of a family; the vision towers and image encoders take their sizes from the header
the same way. Tokenizers are built by `graft_core.text.tokenize`, which checks each one
against golden ids of the release's own `tokenizer.json`.

Load configs through `graft_core.configs` (`config_dir`, `load_config`) rather than by path.
