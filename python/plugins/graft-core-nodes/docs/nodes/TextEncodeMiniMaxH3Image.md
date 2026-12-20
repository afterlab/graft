# Text encode (MiniMax H3-Image)

Encode a prompt for MiniMax H3-Image with its Qwen3-VL-32B encoder (the H3 one): the text as written, no chat template, read at layer 50. H3-Image is guidance-distilled: there is no negative prompt.

## Inputs

- **Text encoder** (`Clip<h3_image>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<h3_image>`)

Node type `graft.core@1.0/TextEncodeMiniMaxH3Image`, category `conditioning/text-encode`.
