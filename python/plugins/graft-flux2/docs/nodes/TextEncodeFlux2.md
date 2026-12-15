# Text encode (FLUX.2)

Encode a prompt for FLUX.2. klein: its Qwen3 text encoder (Load FLUX.2 klein text encoder), the chat template with thinking off, padded to max_length tokens, the hidden states of layers 9, 18 and 27 (Qwen3-4B serves klein 4B, Qwen3-8B klein 9B). dev: the Mistral-Small-3 encoder (Load FLUX.2 text encoder), its system + user format, layers 10, 20 and 30. A negative prompt (base models) is a second encode.

## Inputs

- **Text encoder** (`Clip<flux2>`)
- **text** (`String`, default "")
- **max_length** (`Int`, default 512, advanced): Tokens per prompt, padding included (512 as the release); longer prompts are cut off.

## Outputs

- **conditioning** (`Conditioning<flux2>`)

Node type `graft.flux2@1.0/TextEncodeFlux2`, category `conditioning/text-encode`.
