# Text encode (FLUX 3)

Encode a prompt for FLUX 3 with its Qwen3-VL-4B text encoder: the chat template, padded to a multiple of 80 tokens, the hidden states of layers 4, 8, ..., 32. The text is used as written (no weight markup; FLUX 3 reads long, detailed captions: see the FLUX 3 prompt upsampler). A layout (FLUX 3 layout box) is appended as the caption's box table; cite each box in the text as <id>. A negative prompt (base model) is a second encode.

## Inputs

- **Text encoder** (`Clip<flux3>`)
- **text** (`String`, default "")
- **layout** (`String`, optional): Boxes from FLUX 3 layout box, written after the text as its box table.
- **max_length** (`Int`, default 8192, advanced): Tokens kept per prompt (8192 as the release); longer prompts are cut off.

## Outputs

- **conditioning** (`Conditioning<flux3>`)

Node type `graft.flux2@1.0/TextEncodeFlux3`, category `conditioning/text-encode`.
