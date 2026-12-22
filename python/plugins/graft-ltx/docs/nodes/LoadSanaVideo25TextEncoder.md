# Load SANA-Video 2.5 text encoder

Load SANA's Qwen3-VL-4B-Instruct as released: its Hugging Face folder (two safetensors shards, tokenizer and config). The language model only; six of its layers condition the video. A single-file Qwen3-VL-4B goes through Load text encoder with family sana_video25. weight_dtype fp8 halves its memory; residency unload_after_use frees it before the transformer loads.

## Inputs

- **Text encoder** (`ModelDir<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the files, bf16). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<sana_video25>`)

Node type `graft.ltx@1.0/LoadSanaVideo25TextEncoder`, category `loaders/text-encoders`.
