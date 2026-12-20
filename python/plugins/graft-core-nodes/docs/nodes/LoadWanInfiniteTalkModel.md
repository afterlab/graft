# Load Wan InfiniteTalk model

Load InfiniteTalk or MultiTalk (audio-driven talking video) on Wan 2.1 I2V 14B: the Wan 2.1 I2V 14B DiT (480p or 720p; bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored) and the InfiniteTalk or MultiTalk file from model_patches (single or multi; fp32, fp16 or fp8 as stored), or one Wan file with the audio branch merged in. Defaults: shift 7 (11 suits 720p), 40 steps, text guidance 5 (the Sampler's CFG) and audio guidance 4, 25 fps, 81-frame clips. A model larger than the card streams block by block; a VRAM budget keeps that much on the card.

## Inputs

- **file** (`ModelFile<diffusion_model>`): Wan 2.1 I2V 14B (480p or 720p).
- **InfiniteTalk file** (`ModelFile<model_patch>`, optional): The InfiniteTalk or MultiTalk audio branch (single for one speaker, multi for two); not needed when the Wan file has it merged in.
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the files; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **VRAM budget (GB)** (`Float`, default 0.0, advanced): 0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/LoadWanInfiniteTalkModel`, category `loaders/diffusion-model`.
