# Load SenseNova U1.6

Load SenseNova U1.6 8B-MoT, one model for text and pictures (no VAE, no separate text encoder), as stored: the ComfyUI single files (int8 ConvRot, bf16), the release's Hugging Face folder (bf16 shards with its config and tokenizer) or its GGUF files, which stay GGUF. The tokenizer comes from the folder, or for a single file from the 'SenseNova U1.6 tokenizer' download beside it. Apache-2.0.

## Inputs

- **file** (`ModelFile<diffusion_model>`, optional): A single file (.safetensors or .gguf).
- **folder** (`ModelDir<diffusion_model>`, optional): Or the release's folder (sensenova/SenseNova-U1.6-8B-MoT).
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay quantised). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<sensenova_u16>`)

Node type `graft.core@1.0/LoadSenseNovaU16`, category `loaders/diffusion-model`.
