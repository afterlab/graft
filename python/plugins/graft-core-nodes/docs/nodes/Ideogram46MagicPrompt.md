# Ideogram 4.6 magic prompt

Rewrite a short prompt into the JSON caption Ideogram 4.6 was trained on, as the release does: its LoRA on the Qwen3-VL-8B (Load LLM of the text encoder file), applied only while the text is written. Without pictures two calls (a brief, then the caption) for the width x height aspect ratio; with pictures one call that writes the edit instruction. The system prompts come with the release: system_prompts.json beside the LoRA file. Ideogram 4.6 dev is under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue; above it you need a licence from Ideogram.

## Inputs

- **LLM** (`Opaque<graft.core.llm>`)
- **lora** (`ModelFile<lora>`): The magic prompt LoRA.
- **prompt** (`String`, default "")
- **width** (`Int`, default 2048): Text to image: the output's aspect ratio.
- **height** (`Int`, default 2048)
- **image_1** (`Image`, optional): A reference picture (edit).
- **image_2** (`Image`, optional)
- **image_3** (`Image`, optional)
- **image_4** (`Image`, optional)
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **max_new_tokens** (`Int`, default 4096, advanced): Per call; an answer cut off at it is an error.

## Outputs

- **text** (`String`)
- **brief** (`String`)

Node type `graft.core@1.0/Ideogram46MagicPrompt`, category `text/llm`.
