# Load ACE Flash language model

Load an ACE Music V1 Flash language-model folder: lm (bf16), lm-int8, lm-int4 (group 32), lm-fp8 or lm-mxfp8, with its tokenizer and loop weights. Loop depth: how many times the 8 core layers run per token (2 as upstream; the model was trained at 1, 2 and 3).

## Inputs

- **Language model** (`ModelDir<llm>`)
- **loop_depth** (`String`, default 2)
- **dtype** (`String`, default auto, advanced): Compute dtype (auto: bf16, as upstream on a GPU); quantised folders stay quantised and dequantise per layer.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **LM** (`Model<ace_flash_lm>`)

Node type `graft.music@1.1/LoadAceFlashLM`, category `music/ace-flash`.
