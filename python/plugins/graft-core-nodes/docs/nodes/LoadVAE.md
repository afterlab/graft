# Load VAE

Load a KL autoencoder: SD-family (4 channels, including decoder-only files of both kinds) or the FLUX autoencoder (16 channels). A file without a usable encoder decodes but cannot encode. SD 1.x and SDXL autoencoders look alike: auto reads the file's registry architecture (SDXL for a 4-channel file); choose sd15 for an SD 1.x VAE so its latent scale (0.18215) is used.

## Inputs

- **VAE** (`ModelFile<vae>`)
- **family** (`String`, default auto): Which model family the VAE serves; auto uses the architecture the registry detected for the file (a shared autoencoder, e.g. the FLUX.1 one for Z-Image, needs the family set).
- **dtype** (`String`, default auto, advanced): auto: bf16 where supported, else fp32 (fp16 overflows in the SD VAE).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **VAE** (`Vae<A>`)

Node type `graft.core@1.1/LoadVAE`, category `loaders/vae`.
