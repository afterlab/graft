# Load ACE-Step text encoder

Load the Qwen3-Embedding-0.6B folder ACE-Step 1.5 encodes captions and lyrics with (weights and tokenizer.json).

## Inputs

- **Text encoder** (`ModelDir<text_encoder>`)
- **dtype** (`String`, default auto, advanced): Weights and compute dtype (auto: bf16, as upstream on a GPU).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<ace_step>`)

Node type `graft.music@1.1/LoadAceStepTextEncoder`, category `music/ace-step`.
