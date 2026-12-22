# Load MOSS-SoundEffect VAE

Load the DAC decoder of MOSS-SoundEffect (the release's vae_128d_48k.pth: 128 latent channels to 48 kHz mono). The file is a pickle and is read weights-only: one that holds anything but tensors and plain numbers is refused.

## Inputs

- **VAE** (`ModelFile<vae>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **VAE** (`Vae<moss_sfx>`)

Node type `graft.music@1.0/LoadMossSfxVAE`, category `music/moss-sfx`.
