# Load FLUX 3 prompt upsampler

Load the FLUX 3 prompt upsampler (a Qwen3.5-9B fine-tune: the GGUF or safetensors file) for the FLUX 3 prompt upsampler node; mmproj is its GGUF vision file, needed to upsample edits from reference pictures. The release's system_prompts.json must be beside the model or the mmproj file.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **mmproj** (`ModelFile<text_encoder>`, optional): The upsampler's GGUF vision file (mmproj), for edits.
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; GGUF stays quantised). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else streamed; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **LLM** (`Opaque<graft.core.llm>`)

Node type `graft.flux2@1.1/LoadFlux3Upsampler`, category `loaders/llm`.
