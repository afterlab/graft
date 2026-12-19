# Load Stable Audio 3 text encoder

Load the T5Gemma b-b-ul2 encoder (one safetensors file with the tokenizer inside) that Stable Audio 3 reads prompts with.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **device** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<stable_audio>`)

Node type `graft.music@1.0/LoadStableAudio3TextEncoder`, category `music/stable_audio3`.
