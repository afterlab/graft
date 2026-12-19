# Load ACE-Step 1.5

Load an ACE-Step 1.5 DiT file (turbo, base, sft or XL; the ACE-Music and the Comfy-Org files share the layout). The variant comes from the config.json beside the file or its name unless set; a silence_latent.pt beside it is used, else the silence latent is made with the VAE.

## Inputs

- **model** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): turbo: CFG-distilled, 8 steps. base / sft: guidance, 32 / 50 steps, and the lego, extract and complete tasks.
- **dtype** (`String`, default bf16, advanced): Weights and compute dtype (bf16 as upstream on a GPU).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.music@1.0/LoadAceStepModel`, category `music/ace_step`.
