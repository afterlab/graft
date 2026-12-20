# Load MiniMax H3 model

Load a MiniMax H3 transformer (video with sound) from a single file: the T2VA / FL2VA checkpoint, or the Ref2VA one (its own file, named ref2va) for Text encode with references. bf16, int8 / fp8 and the other quantised formats stay as stored, GGUF stays GGUF. It is guidance-distilled: one pass per step, CFG 1, no negative prompt; the video samples on a sigma shift of 12 and the sound on 3 in the same run (scheduler simple, euler; 20 steps, 8 for a draft, 4 or 8 with a turbo LoRA; lcm gives the re-noising update some few-step LoRAs were trained with). Use with Load text encoder (the MiniMax H3 Qwen3-VL-32B file), Load VAE (the H3 video VAE and the H3 audio VAE) and Empty MiniMax H3 latent. 768p x 15 s is about 108k rows in one attention sequence: minutes per step on one card; try 448x256 or 640x384 and 5 s first.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/LoadMiniMaxH3Model`, category `loaders/diffusion-model`.
