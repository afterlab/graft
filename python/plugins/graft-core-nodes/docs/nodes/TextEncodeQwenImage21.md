# Text encode (Qwen-Image 2.1)

Encode a prompt for Qwen-Image 2.1 with its Qwen3-VL-8B text encoder (the release's template and layer). Plain text: weight markup is removed. The model samples without guidance; a negative prompt is only read with CFG above 1.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeQwenImage21`, category `conditioning/text-encode`.
