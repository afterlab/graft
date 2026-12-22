# Load MOSS-SoundEffect text encoder

Load the Qwen3-1.7B text encoder of MOSS-SoundEffect (the first of the release's two safetensors files holds every tensor the encoder uses; lm_head is never loaded).

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<moss_sfx>`)

Node type `graft.music@1.0/LoadMossSfxTextEncoder`, category `music/moss-sfx`.
