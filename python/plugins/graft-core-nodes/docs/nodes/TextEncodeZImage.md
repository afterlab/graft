# Text encode (Z-Image)

Encode a prompt for Z-Image with the Qwen3-4B text encoder (LoadTextEncoder, family zimage): the chat template with thinking on, the second-to-last layer, up to 512 tokens. Chinese and English prompts both work; text to render goes in quotes. A negative prompt (Base with CFG) is a second encode.

## Inputs

- **Text encoder** (`Clip<zimage>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<zimage>`)

Node type `graft.core@1.0/TextEncodeZImage`, category `conditioning/text-encode`.
