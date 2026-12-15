# Describe image

Write a description of every picture with a VL model (Qwen3-VL, Qwen2.5-VL, Qwen3.5 file with its vision tower), one run per picture. The default preset captions in one paragraph; the prompt can say what to look at. Use Save Text to write the descriptions next to the saved images.

## Inputs

- **LLM** (`Opaque<graft.core.llm>`)
- **images** (`Image`)
- **prompt** (`String`, default Describe this image.)
- **system** (`String`, default "", advanced): System turn; empty uses the preset's.
- **preset** (`String`, default none): Prompt recipe: system text, sampling defaults and whether pictures are used. Model-specific enhancer texts are read from files beside the model (see the node's help).
- **max_new_tokens** (`Int`, default 0, advanced): 0 uses the preset's value, else 512.
- **temperature** (`Float`, default -1.0, advanced): -1 uses the preset's value, else the model's own default.
- **top_p** (`Float`, default -1.0, advanced): -1 uses the preset's value, else the model's own default.
- **top_k** (`Int`, default -1, advanced): -1 uses the preset's value, else the model's own default. 0 turns it off.
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **greedy** (`Bool`, default false, advanced): Always take the most likely token (same text every run).
- **stop** (`String`, default "", advanced): Stop strings, one per line; the text is cut at the first.
- **thinking** (`Bool`, default false, advanced): Let models with a thinking mode think first (their template's default off here: only the answer is wanted).
- **fast_decode** (`Bool`, default false, advanced): Replay the one-token decode step as a CUDA graph: the same text as without it and fewer kernel launches per token, which helps small models on long outputs; capturing costs 10-20 s on the first call. Falls back by itself when the setup refuses it.

## Outputs

- **Descriptions** (`List<String>`)
- **First description** (`String`)

Node type `graft.core@1.0/Describe`, category `text/llm`.
