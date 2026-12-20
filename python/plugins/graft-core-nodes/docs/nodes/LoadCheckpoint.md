# Load checkpoint (SD 1.x, SDXL)

Load an SDXL or SD 1.x single-file checkpoint as UNet, text encoder(s) and VAE; the family comes from the file. The prediction type (eps, v, or v with zero-terminal SNR) is detected from the file's markers (SD 1.x: or its sidecar YAML) unless set.

## Inputs

- **Checkpoint** (`ModelFile<checkpoint>`)
- **prediction** (`String`, default auto, advanced): auto reads the v_pred / ztsnr markers of the file.
- **dtype** (`String`, default auto, advanced): UNet and text encoders (auto: fp16). The VAE runs in bf16 (fp32 without bf16 support).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **VAE** (`Vae<A>`)

Node type `graft.core@1.0/LoadCheckpoint`, category `loaders/checkpoint`.
