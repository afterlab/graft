# Text encode (MOSS-Image)

Encode a prompt for MOSS-Image with its Qwen3.5-9B text encoder (Load text encoder, family moss): the chat template with thinking on, the final hidden states, up to 4096 tokens, no padding. Natural language, tag lists and the model's JSON layout prompts (boxes in pixels from the image centre) are passed through unchanged; English works best, Chinese works. A negative prompt is a second encode.

## Inputs

- **Text encoder** (`Clip<moss>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<moss>`)

Node type `graft.core@1.0/TextEncodeMoss`, category `conditioning/text-encode`.
