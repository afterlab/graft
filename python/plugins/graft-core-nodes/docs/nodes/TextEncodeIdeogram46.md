# Text encode (Ideogram 4.6)

Encode a prompt for Ideogram 4.6 with its Qwen3-VL-8B text encoder (the release's template, 13 layers). The model was trained on JSON captions (Ideogram 4.6 magic prompt or Ideogram 4.6 caption write them); plain text works too. At most 2048 tokens. It samples without guidance: a negative prompt is only read with CFG above 1.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeIdeogram46`, category `conditioning/text-encode`.
