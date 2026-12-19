# Apply ControlNet

Guide sampling with a ControlNet (or an SD 1.x T2I-Adapter) and a control map. Chain the node to stack controls; the same conditioning works in hires passes, tiled upscales and detailers (the map is cut to each tile or crop).

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional): Receives the same control (the reference behaviour); leave unwired for FLUX without CFG.
- **ControlNet** (`ModelFile<controlnet>`)
- **image** (`Image`): The control map in frame space (from a preprocessor or a pre-made map).
- **strength** (`Float`, default 1.0): How strongly the control guides: a factor on its output (1 = as trained).
- **start_percent** (`Float`, default 0.0): The control starts at this share of the schedule (in model time).
- **end_percent** (`Float`, default 1.0)
- **control_type** (`String`, default auto): Union ControlNets with types or modes only: what the map is (auto is an error for them); ignored by single-type models and by FLUX union models without a mode embedder.
- **VAE** (`Vae<A>`, optional): Needed by FLUX ControlNets in the diffusers layout (the map is VAE-encoded at the sampling size); unused otherwise.
- **mask** (`Mask`, optional, advanced): Where the control applies (frame space).
- **resize** (`String`, default crop, advanced): How the map meets a latent of another aspect: crop to cover, fit with black bars, or stretch.
- **weight_dtype** (`String`, default auto, advanced): ControlNet weights: auto = fp16 (SDXL, SD 1.x, T2I-Adapter) or bf16 (FLUX); fp8_e4m3fn stores linear weights in fp8 and casts them per call (fp16 for a T2I-Adapter).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)

Node type `graft.control@1.1/ApplyControlNet`, category `conditioning/controlnet`.
