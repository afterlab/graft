# Load LLM (Qwen)

Load a decoder LLM (Qwen3, Qwen3.5, and the language models of Qwen3-VL and Qwen2.5-VL; bf16, fp16 or fp8 safetensors) for text generation. All layers and lm_head are loaded (a file without lm_head uses the input embeddings, as the small releases tie them); sampling defaults and end tokens come from a generation_config.json beside the file. Text encoder files of the same models load here too.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto: the accelerator when it fits the free memory, else streamed; stream: offloaded layer by layer; cpu: never on the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **LLM** (`Opaque<graft.core.llm>`)

Node type `graft.core@1.1/LoadLLM`, category `loaders/llm`.
