# Load HunyuanVideo 1.5 text encoder

Load the Qwen2.5-VL-7B text encoder of HunyuanVideo 1.5 (bf16, fp16 or fp8 safetensors; the same file as Qwen-Image's). Only the 26 layers the conditioning reads are built; the vision tower and lm_head are never loaded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.1/LoadHunyuanVideo15TextEncoder`, category `loaders/text-encoders`.
