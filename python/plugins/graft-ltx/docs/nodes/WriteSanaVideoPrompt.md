# Write SANA-Video prompt

Turn a short idea into SANA-Video 2.5's three sections with an instruct model, as the release's rewriter does (its instruction and example, greedy, at most 1024 new tokens). The release uses Qwen3-4B-Instruct-2507: load an instruct Qwen with Load LLM and wire it in. A prompt already in the three sections is only tidied.

## Inputs

- **LLM** (`Opaque<graft.core.llm>`, optional)
- **idea** (`String`, default "")
- **seconds** (`Int`, default 5): The clip's length, told to the model.

## Outputs

- **text** (`String`)

Node type `graft.ltx@1.0/WriteSanaVideoPrompt`, category `text/llm`.
