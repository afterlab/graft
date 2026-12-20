# Load LTX-2.5 text encoder

Load the Gemma 4 12B text encoder of LTX-2.5 (the single file with LTX's text projection; bf16, fp8 or int8 layouts). All 48 blocks are built (the conditioning reads every hidden state); the vision and audio towers are never loaded. device stream runs it block by block from the memory-mapped file (no RAM copy of the 26 GB file), gpu casts it to the storage asked.

## Inputs

- **file** (`ModelFile<text_encoder>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; fp8_e4m3fn halves a bf16 file). Compute is bf16.
- **device** (`String`, default auto, advanced): auto follows the worker's memory mode; stream runs it block by block; cpu is very slow.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<ltx2>`)

Node type `graft.ltx@1.1/LoadLTXTextEncoder`, category `loaders/text-encoders`.
