# Load ACE Flash DiT

Load the ACE Music V1 Flash DiT folder (dit: config.json, weights.safetensors, tokenizer/): the 2B flow transformer and the caption and lyrics encoders.

## Inputs

- **model** (`ModelDir<diffusion_model>`)
- **dtype** (`String`, default bf16, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.music@1.0/LoadAceFlashModel`, category `music/ace_flash`.
