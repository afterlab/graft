# Provenance of the vendored files

| File | Upstream | Licence |
|---|---|---|
| `sdxl/unet/config.json` | `stabilityai/stable-diffusion-xl-base-1.0`, `unet/config.json` | CreativeML Open RAIL++-M (`sdxl/LICENSE.md`) |
| `sdxl/vae/config.json` | same repository, `vae/config.json` | CreativeML Open RAIL++-M |
| `sdxl/scheduler/scheduler_config.json` | same repository, `scheduler/scheduler_config.json` | CreativeML Open RAIL++-M |
| `clip-l/config.json` | same repository, `text_encoder/config.json` | CreativeML Open RAIL++-M (`clip-l/LICENSE.md`) |
| `clip-g/config.json` | same repository, `text_encoder_2/config.json` | CreativeML Open RAIL++-M (`clip-g/LICENSE.md`) |
| `clip-l/tokenizer/*` | same repository, `tokenizer/` (byte-identical to `tokenizer_2/` vocabulary and merges); the BPE vocabulary is OpenAI CLIP's | MIT (`clip-l/tokenizer/LICENSE`) |
| `flux1-dev/config.json`, `flux1-schnell/config.json` | FLUX.1 reference implementation (`black-forest-labs/flux`, `src/flux/util.py`, `FluxParams`), written as a diffusers `FluxTransformer2DModel` config | Apache-2.0 (`flux1-*/LICENSE.md`, `LICENSE-Apache-2.0.txt`) |
| `flux-ae/config.json` | same reference (`AutoEncoderParams`: `ch 128`, `ch_mult [1, 2, 4, 4]`, `num_res_blocks 2`, `z_channels 16`, `scale_factor 0.3611`, `shift_factor 0.1159`), written as a diffusers `AutoencoderKL` config | Apache-2.0 (`flux-ae/LICENSE.md`) |
| `t5-xxl/config.json` | `google/t5-v1_1-xxl`, `config.json` (architectures set to `T5EncoderModel`) | Apache-2.0 (`t5-xxl/LICENSE.md`) |
| `t5-xxl/tokenizer/*` | `google/t5-v1_1-xxl` tokenizer in `tokenizers` JSON form (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`); the same tokenizer the FLUX.1 releases use as `tokenizer_2` | Apache-2.0 |

The files are unmodified copies except where the table says a config was written from the reference
implementation's parameters (the FLUX repositories on the model hub are gated, so their configs are not
copied). The configs describe architectures only; no weights are vendored.
