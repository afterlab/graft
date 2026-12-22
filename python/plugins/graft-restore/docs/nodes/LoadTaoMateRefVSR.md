# Load TaoMate RefVSR

Read the TaoMate-RefVSR folder (adapter.safetensors, upsampler.safetensors, config.json; both weight files must come from one release) and put its generator adapter on a MiniMax H3 Ref2VA model (Load MiniMax H3 model with the Ref2VA file; the T2VA / FL2VA file is refused). The adapter runs as a side path on quantised and GGUF weights. Weights: MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue) and the release's notice: for academic research and demonstration, no commercial use.

## Inputs

- **model** (`Model<h3>`): The MiniMax H3 Ref2VA transformer (Load MiniMax H3 model).
- **TaoMate folder** (`ModelDir<diffusion_model>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<h3>`)
- **TaoMate** (`Model<taomate_refvsr>`)

Node type `graft.restore@1.0/LoadTaoMateRefVSR`, category `loaders/restore`.
