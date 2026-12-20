# Load Stable Audio 3 VAE

Load the SAME autoencoder of Stable Audio 3 (44.1 kHz stereo, 256 channels, 4096x), from its own file or from the checkpoint that holds it (pretransform.model.*). The core Load VAE node loads the same files.

## Inputs

- **VAE** (`ModelFile<vae>`)
- **dtype** (`String`, default auto, advanced): auto: bf16.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **VAE** (`Vae<stable_audio>`)

Node type `graft.music@1.1/LoadStableAudio3VAE`, category `music/stable-audio3`.
