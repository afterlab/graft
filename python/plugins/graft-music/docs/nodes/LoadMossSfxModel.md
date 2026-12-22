# Load MOSS-SoundEffect model

Load the MOSS-SoundEffect v2.0 audio DiT (1.4B, one safetensors file, fp32 in the release; bf16 on the card). Wire it to the Sampler with Text encode (MOSS-SoundEffect) prompts and an Empty MOSS-SoundEffect latent.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **dtype** (`String`, default auto, advanced): auto: bf16.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.music@1.0/LoadMossSfxModel`, category `music/moss-sfx`.
