# Load Qwen-Image model

Load a Qwen-Image transformer (20B) from a single file: Qwen-Image, 2512, Qwen-Image-Edit 2509 / 2511 or Qwen-Image-Layered. bf16, fp8 and mixed fp8 stay as stored, GGUF stays GGUF. Samples with true CFG (4 by default) and the release's shift. Use with Load text encoder (a Qwen2.5-VL-7B file) and Load VAE (the Qwen-Image VAE, or the Layered RGBA VAE for Layered). A Q4 GGUF with CFG does not fit 24 GB whole: set a VRAM budget to keep part of it on the card and stream the rest.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): Which release the file is. Edit and text-to-image files have the same weights: auto reads layered (and a 2511 marker some conversions carry) from the file, then edit_2511 / edit_2509 (a name with edit and no 2511) and 2512 from the file name. edit_2511 modulates the edit pictures at t = 0; base and 2512 sample the same way.
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **VRAM budget (GB)** (`Float`, default 0.0, advanced): 0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadQwenImageModel`, category `loaders/diffusion-model`.
