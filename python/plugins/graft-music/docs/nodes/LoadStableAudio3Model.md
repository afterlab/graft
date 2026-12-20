# Load Stable Audio 3 model

Load a Stable Audio 3 checkpoint (small music, small sfx or medium; the file also holds the SAME autoencoder, which Load Stable Audio 3 VAE reads). variant auto takes 'base' from the file name: distilled models sample in 8 ping-pong steps without guidance, base models in about 50 steps with guidance.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto)
- **dtype** (`String`, default auto, advanced): auto: bf16.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.music@1.1/LoadStableAudio3Model`, category `music/stable-audio3`.
