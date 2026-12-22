# Load Overtone model

Read an Overtone model: base (30.8M) or small (18.7M), told apart by the file. The release's JSON beside the file (overtone-base.json) is read when it is there and must belong to it. auto computes in float32, as the release does.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<overtone>`)

Node type `graft.restore@1.0/LoadOvertoneModel`, category `loaders/restore`.
