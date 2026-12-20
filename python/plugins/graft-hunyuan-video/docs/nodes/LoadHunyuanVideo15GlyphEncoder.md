# Load HunyuanVideo 1.5 glyph encoder

Load the byT5-small glyph encoder of HunyuanVideo 1.5 (Glyph-SDXL-v2). It encodes the text a prompt quotes ("..." or curly quotes) so the video can show it written; prompts without quotes do not use it.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **device** (`String`, default auto, advanced): auto follows the worker's memory mode; cpu keeps it off the card (it is small).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Glyph encoder** (`Clip<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.0/LoadHunyuanVideo15GlyphEncoder`, category `loaders/text-encoders`.
