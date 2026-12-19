# Load HunyuanVideo 1.5 model

Load a HunyuanVideo 1.5 transformer (480p or 720p, text or image to video, cfg- or step-distilled, or the 720p / 1080p super-resolution one) from a single file: bf16 / fp16 / scaled fp8 safetensors, kept in the file's format. The variant (and so the flow shift, step count and CFG the release uses) is read from the file; set it when the file does not say. 480p: shift 5, CFG 6, 50 steps; 720p T2V shift 9, I2V shift 7; cfg-distilled files CFG 1; the step-distilled 480p I2V file 8 to 12 steps at CFG 1; super-resolution shift 2, CFG 1, 6 steps (720p) or 8 (1080p).

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto, advanced): auto: from the file's metadata or name. Sets the flow shift (the Sampler's steps and CFG stay yours).
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.hunyuan_video@1.0/LoadHunyuanVideo15Model`, category `loaders/diffusion-model`.
