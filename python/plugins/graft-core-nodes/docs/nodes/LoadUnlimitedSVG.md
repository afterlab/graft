# Load Unlimited-SVG

Load Baidu's Unlimited-SVG (MIT): the release's folder, its bf16 file with the index, config.json and tokenizer. The GGUF, MLX and fp8 copies made for other programs are refused. On a GPU it runs in bf16 (about 7 GB of card memory), on the processor in float32.

## Inputs

- **model** (`ModelDir<captioner>`): The Unlimited-SVG folder.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Unlimited-SVG** (`Opaque<graft.core.unlimited_svg>`)

Node type `graft.core@1.0/LoadUnlimitedSVG`, category `image/unlimited-svg`.
