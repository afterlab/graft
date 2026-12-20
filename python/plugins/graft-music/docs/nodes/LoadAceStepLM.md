# Load ACE-Step language model

Load an ACE-Step 5 Hz language model folder (0.6B, 1.7B or 4B; Qwen3 with the audio-code vocabulary).

## Inputs

- **Language model** (`ModelDir<llm>`)
- **dtype** (`String`, default auto, advanced): Weights and compute dtype (auto: bf16, as upstream on a GPU).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **LM** (`Model<ace_step_lm>`)

Node type `graft.music@1.1/LoadAceStepLM`, category `music/ace-step`.
