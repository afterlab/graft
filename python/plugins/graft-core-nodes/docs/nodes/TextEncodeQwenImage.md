# Text encode (Qwen-Image)

Encode a prompt for Qwen-Image with its Qwen2.5-VL-7B text encoder (the release's template and layer, up to 1024 tokens). Plain text: weight markup is removed. Qwen-Image samples with true CFG, so the negative prompt is read (an empty one is the release's single space).

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeQwenImage`, category `conditioning/text-encode`.
