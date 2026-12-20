# Load ACE-Step VAE

Load the ACE-Step 1.5 audio VAE (Oobleck, 48 kHz stereo, 64 channels at 25 frames per second; the diffusers and the stable-audio-tools layouts). The core Load VAE node loads the same files.

## Inputs

- **VAE** (`ModelFile<vae>`)
- **dtype** (`String`, default auto, advanced): auto: fp32, as upstream (the decoder is sensitive to half precision).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **VAE** (`Vae<ace_step>`)

Node type `graft.music@1.1/LoadAceStepVAE`, category `music/ace-step`.
