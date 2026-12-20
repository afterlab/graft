# Load SCAIL-2 model

Load SCAIL-2 (character animation and replacement on Wan 2.1 14B) from a single file: fp16, scaled fp8, int8 / ConvRot int8, nvfp4 / mxfp8 mixes and GGUF stay as stored. Its DPO and relight LoRAs load with Load LoRA. Condition it with SCAIL-2 animate.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced)
- **memory_mode** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<wan21>`)

Node type `graft.core@1.1/LoadScail2Model`, category `loaders/diffusion-model`.
