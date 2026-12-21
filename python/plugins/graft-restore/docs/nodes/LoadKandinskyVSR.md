# Load Kandinsky VSR

Read the Kandinsky 6.0 VSR bundle folder (transformer/, latent_upscaler/, scheduler/) and its video VAE (the KVAE folder; empty: the bundle's own vae/). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.

## Inputs

- **Model folder** (`ModelDir<diffusion_model>`)
- **VAE folder** (`ModelDir<vae>`, optional): The KVAE folder (vae/diffusion_pytorch_model.safetensors); empty: the bundle's vae/.
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<kandinsky_vsr>`)
- **Latent upscaler** (`Model<kandinsky_vsr_upscaler>`)
- **VAE** (`Model<kandinsky_vsr_vae>`)

Node type `graft.restore@1.0/LoadKandinskyVSR`, category `loaders/restore`.
