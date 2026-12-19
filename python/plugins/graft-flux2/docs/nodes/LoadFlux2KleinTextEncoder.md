# Load FLUX.2 klein text encoder

Load the Qwen3 text encoder of FLUX.2 klein: Qwen3-4B for klein 4B, Qwen3-8B for klein 9B (bf16, fp8 or fp8 mixed safetensors, or GGUF). Only the 27 layers the conditioning reads are built; lm_head is never loaded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<flux2>`)

Node type `graft.flux2@1.1/LoadFlux2KleinTextEncoder`, category `loaders/text-encoders`.
