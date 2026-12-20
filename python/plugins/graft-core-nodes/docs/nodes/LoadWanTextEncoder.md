# Load Wan text encoder

Load the umT5-XXL text encoder of Wan 2.1 / 2.2 (bf16, fp16, scaled fp8 or GGUF; the file's embedded tokenizer or the bundled one). family auto follows the model it is wired with: wan21 for Wan 2.1 and Wan 2.2 A14B, wan22 for Wan 2.2 TI2V 5B.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **family** (`String`, default auto): auto: the family of the model it is wired with. wan21: Wan 2.1 and Wan 2.2 A14B (16-channel latent); wan22: Wan 2.2 TI2V 5B (48-channel latent).
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto follows the worker's memory mode; stream runs it block by block from RAM; cpu never uses the card.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<A>`)

Node type `graft.core@1.1/LoadWanTextEncoder`, category `loaders/text-encoders`.
