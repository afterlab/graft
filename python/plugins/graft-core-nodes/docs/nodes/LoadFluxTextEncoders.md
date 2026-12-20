# Load FLUX.1 text encoders

Load CLIP-L and T5-XXL (fp16, fp8 or GGUF, kept in the file's format) as the FLUX text encoders. t5_dtype re-stores plain weights; device auto runs the encoders on the CPU when they do not fit the card's free memory.

## Inputs

- **CLIP-L** (`ModelFile<text_encoder>`)
- **T5** (`ModelFile<text_encoder>`)
- **T5 Dtype** (`String`, default auto, advanced): Storage of the T5 linear weights (auto: as the file; GGUF stays quantised). Compute is bf16.
- **device** (`String`, default auto, advanced): cpu keeps both encoders off the card; auto picks cpu when their weights exceed half of it or the memory free now.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<flux1>`)

Node type `graft.core@1.0/LoadFluxTextEncoders`, category `loaders/text-encoders`.
