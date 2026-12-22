# Load Loxi-Edit model

Read the Loxi-Edit folder as released: high_noise_model/ and low_noise_model/ (one weights file each: bf16 as released, or fp16, fp8, int8 or GGUF copies) and replace.npz (its fixed text context). Each expert is a Wan 2.1 1.3B text-to-video network; the two together run the four steps of every chunk. Use it with Loxi-Edit replace character.

## Inputs

- **Model folder** (`ModelDir<diffusion_model>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<loxi_edit>`)

Node type `graft.core@1.0/LoadLoxiEditModel`, category `loaders/diffusion-model`.
