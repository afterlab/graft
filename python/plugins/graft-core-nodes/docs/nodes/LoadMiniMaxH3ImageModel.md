# Load MiniMax H3-Image model

Load a MiniMax H3-Image transformer from a single file: bf16, w4a8 / int8 / fp8 and the other quantised formats stay as stored, GGUF stays GGUF. The model is step-distilled: it samples its own 6-step grid (one output head per step) without guidance, so steps 6 and no negative prompt. Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B file) and Load VAE (the H3-Image VAE).

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadMiniMaxH3ImageModel`, category `loaders/diffusion-model`.
