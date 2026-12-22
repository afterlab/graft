# Load SANA-Video 2.5 model

Load the SANA-Video 2.5 transformer (14.3B video and 2.6B audio towers) from its single file, as stored: NVIDIA's bf16 base and few-step files, and the ComfyUI repacks (int8, fp8 and the other quantised layouts Graft reads). The few-step model is told by its tensors and samples 8 or 4 steps without guidance; the base model 30 steps with its two-part guidance (Sampler cfg 6 for the video, audio 7). The node says which in its variant output. The few-step files (NVIDIA's and the ComfyUI repacks) are labelled with the MiniMax H3 Community License, which NVIDIA's docs name for the few-step model (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue); the base file with Apache-2.0: docs/families/sana-video-2.5.md says why.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay quantised). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)
- **variant** (`String`)

Node type `graft.ltx@1.0/LoadSanaVideo25Model`, category `loaders/diffusion-model`.
