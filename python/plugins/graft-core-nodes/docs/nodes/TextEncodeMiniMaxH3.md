# Text encode (MiniMax H3)

Encode a prompt for MiniMax H3 (video with sound) with its Qwen3-VL-32B encoder: the text as written, no chat template, read at layer 50. H3 is guidance-distilled: there is no negative prompt. Describe the sound in the prompt too.

## Inputs

- **Text encoder** (`Clip<h3>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<h3>`)

Node type `graft.core@1.0/TextEncodeMiniMaxH3`, category `conditioning/text-encode`.
