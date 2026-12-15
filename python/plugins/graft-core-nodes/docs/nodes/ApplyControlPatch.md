# Apply control patch

Guide sampling with a control patch and a control map (canny, depth, pose, line art, ... from a preprocessor): Fun ControlNet Union for Z-Image, Qwen-Image and Qwen-Image 2.1 (the map is encoded with the model's VAE), or an Anima ControlNet-LLLite. The patch runs inside the network while sampling and is removed afterwards; chain the node to stack controls. The same conditioning works in hires passes and tiled upscales.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional): Receives the same control, as the reference pipelines do; leave unwired to control the positive side only.
- **Control patch** (`ModelFile<model_patch>`)
- **image** (`Image`): The control map in frame space.
- **strength** (`Float`, default 1.0): Scale of the control (the releases suggest 0.65 to 1.0).
- **start_percent** (`Float`, default 0.0): The control starts at this share of the schedule (in model time). Qwen-Image 2.1 with the loader's kv_cache on needs the whole schedule (0 to 1).
- **end_percent** (`Float`, default 1.0)
- **VAE** (`Vae<A>`, optional): The model's VAE: Fun ControlNet Union reads the map as a latent at the sampling size; LLLite does not use it.
- **resize** (`String`, default crop, advanced): How the map meets a latent of another aspect: crop to cover, fit with black bars, or stretch.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)

Node type `graft.core@1.0/ApplyControlPatch`, category `conditioning/controlnet`.
