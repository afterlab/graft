# Load text encoder (Qwen3, Qwen-VL)

Load a decoder-LLM text encoder (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5; bf16, fp16 or fp8 safetensors, or GGUF) for a model family. Only the layers the family's conditioning reads are built; lm_head is never loaded, a VL file's vision tower only when pictures are encoded. device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **family** (`String`, default auto): The model family this encoder conditions (its text slot decides the recipe and depth). auto: from the file, and from the model it is wired with when one encoder serves several families.
- **mmproj** (`ModelFile<text_encoder>`, optional, advanced): Vision tower of a GGUF VL encoder (its mmproj GGUF file), read when pictures are encoded.
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card.
- **vision** (`String`, default auto, advanced): Load the vision tower of a VL encoder when images are wired (auto); off never loads it.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<A>`)

Node type `graft.core@1.1/LoadTextEncoder`, category `loaders/text-encoders`.
