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
| `qwen-tokenizer/vocab.json`, `merges.txt` | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` (byte-identical vocabulary in `Qwen/Qwen3-VL-4B-Instruct` and `Qwen/Qwen2.5-VL-7B-Instruct`; their merges differ only by the `#version` header line) | Apache-2.0 (`qwen-tokenizer/LICENSE.md`) |
| `qwen3/config.json`, `qwen3/tokenizer_config.json` | `Qwen/Qwen3-4B` at `1cfa9a7208912126459214e8b04321603b3df60c` | Apache-2.0 (`qwen3/LICENSE.md`) |
| `qwen3-vl/config.json`, `qwen3-vl/tokenizer_config.json` | `Qwen/Qwen3-VL-4B-Instruct` at `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 (`qwen3-vl/LICENSE.md`) |
| `qwen2.5-vl/config.json`, `qwen2.5-vl/tokenizer_config.json` | `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5` | Apache-2.0 (`qwen2.5-vl/LICENSE.md`) |
| `qwen3.5/config.json`, `qwen3.5/tokenizer/*` | `Qwen/Qwen3.5-9B` at `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Apache-2.0 (`qwen3.5/LICENSE.md`) |
| `qwen4/config.json` | written from the metadata of `bartowski/Qwen4-35B-A3B-GGUF` at `beca70cfdea28322e3ed11e224848936fb0ccfc6` (sizes, rotary sections, experts, hyper-connections, indexer, n-gram heads and their seed, checked against the file's layer multipliers and head sizes; the linear attention's sigmoid output gate, `output_gate_type`, which the file has no key for, as llama.cpp's `qwen4exp` graph runs it) and the defaults of transformers' `Qwen4MoeConfig` (5.27.1); the release `Qwen/Qwen4-35B-A3B` uses Qwen3.5's tokenizer and processor (`qwen3.5/`) | Apache-2.0 (`qwen4/LICENSE.md`) |
| `qwen3-vl/preprocessor_config.json`, `qwen3-vl/video_preprocessor_config.json` | `Qwen/Qwen3-VL-4B-Instruct` at `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache-2.0 (`qwen3-vl/LICENSE.md`) |
| `qwen2.5-vl/preprocessor_config.json` | `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5` | Apache-2.0 (`qwen2.5-vl/LICENSE.md`) |
| `qwen3.5/preprocessor_config.json`, `qwen3.5/video_preprocessor_config.json` | `Qwen/Qwen3.5-9B` at `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Apache-2.0 (`qwen3.5/LICENSE.md`) |
| `clip-vit-h/config.json`, `clip-vit-h/preprocessor_config.json` | `Wan-AI/Wan2.1-I2V-14B-480P-Diffusers` at `b184e23a8a16b20f108f727c902e769e873ffc73`, `image_encoder/config.json` and `image_processor/preprocessor_config.json` (OpenCLIP ViT-H/14) | Apache-2.0 (`clip-vit-h/LICENSE.md`) |
| `siglip/config.json`, `siglip/preprocessor_config.json` | `google/siglip-so400m-patch14-384` at `9fdffc58afc957d1a03a25b10dba0329ab15c2a3` | Apache-2.0 (`siglip/LICENSE.md`) |
| `siglip2/config.json`, `siglip2/preprocessor_config.json` | `google/siglip2-so400m-patch16-naflex` at `cc24074f717b612951c2dead130904ab9b65a81e` | Apache-2.0 (`siglip2/LICENSE.md`) |
| `umt5/tokenizer/*` | `google/umt5-xxl` at `66cb9e7e85526fe440a945569e42c72fb6cbc0ad` (`spiece.model`, `tokenizer_config.json`, `special_tokens_map.json`) | Apache-2.0 (`umt5/LICENSE.md`) |
| `t5-xxl/tokenizer/*` | `google/t5-v1_1-xxl` tokenizer in `tokenizers` JSON form (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`); the same tokenizer the FLUX.1 releases use as `tokenizer_2` | Apache-2.0 |

The files are unmodified copies except where the table says a config was written from the reference
implementation's parameters (the FLUX repositories on the model hub are gated, so their configs are not
copied). The configs describe architectures only; no weights are vendored.
