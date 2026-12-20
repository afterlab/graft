# Load FLUX.2 text encoder

Load the Mistral-Small-3 24B text encoder of FLUX.2 dev (bf16, fp8 or nvfp4 comfy_quant safetensors, or GGUF). Only the 30 blocks the conditioning reads are built; the vision tower and lm_head are never loaded. The 4-bit file is about 12 GB and runs resident in its own phase before the transformer loads. klein uses Load FLUX.2 klein text encoder.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; nvfp4 and GGUF stay as stored). Compute is bf16.
- **device** (`String`, default auto, advanced): auto follows the worker's memory mode; stream runs it block by block from RAM; cpu is very slow.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<flux2>`)

Node type `graft.flux2@1.1/LoadFlux2TextEncoder`, category `loaders/text-encoders`.
