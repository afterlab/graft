# Load YuE2

Load the YuE2 music model folder (config.json, model.safetensors, qwen.tiktoken) and the YuE2 VAE.

## Inputs

- **model** (`ModelDir<music_model>`): The YuE2-3B folder.
- **VAE** (`ModelFile<vae>`): model.safetensors of the YuE2-Vae folder.
- **dtype** (`String`, default auto, advanced): auto: bf16 on a GPU, fp32 on the CPU. The VAE always runs in fp32.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<yue2>`)
- **VAE** (`Vae<yue2>`)

Node type `graft.music@1.0/LoadYuE2`, category `music/yue2`.
