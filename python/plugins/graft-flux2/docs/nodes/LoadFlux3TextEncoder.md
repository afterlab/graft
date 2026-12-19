# Load FLUX 3 text encoder

Load the Qwen3-VL-4B text encoder of FLUX 3 (bf16, fp8 or int8 safetensors, or GGUF). Only the 32 layers the conditioning reads are built; the vision tower and lm_head are never loaded.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<flux3>`)

Node type `graft.flux2@1.1/LoadFlux3TextEncoder`, category `loaders/text-encoders`.
