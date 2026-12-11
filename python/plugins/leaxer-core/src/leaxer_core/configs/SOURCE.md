# Provenance of the vendored files

| File | Upstream | Licence |
|---|---|---|
| `sdxl/unet/config.json` | `stabilityai/stable-diffusion-xl-base-1.0`, `unet/config.json` | CreativeML Open RAIL++-M (`sdxl/LICENSE.md`) |
| `sdxl/vae/config.json` | same repository, `vae/config.json` | CreativeML Open RAIL++-M |
| `sdxl/scheduler/scheduler_config.json` | same repository, `scheduler/scheduler_config.json` | CreativeML Open RAIL++-M |
| `clip-l/config.json` | same repository, `text_encoder/config.json` | CreativeML Open RAIL++-M (`clip-l/LICENSE.md`) |
| `clip-g/config.json` | same repository, `text_encoder_2/config.json` | CreativeML Open RAIL++-M (`clip-g/LICENSE.md`) |
| `clip-l/tokenizer/*` | same repository, `tokenizer/` (byte-identical to `tokenizer_2/` vocabulary and merges); the BPE vocabulary is OpenAI CLIP's | MIT (`clip-l/tokenizer/LICENSE`) |

The files are unmodified copies. The configs describe architectures only; no weights are vendored.
