# Load ACE Flash model

Load the ACE Music V1 Flash DiT folder (dit: config.json, weights.safetensors, tokenizer/): the 2B flow transformer and the caption and lyrics encoders.

## Inputs

- **folder** (`ModelDir<diffusion_model>`)
- **dtype** (`String`, default auto, advanced): auto: bf16.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.music@1.1/LoadAceFlashModel`, category `music/ace-flash`.
