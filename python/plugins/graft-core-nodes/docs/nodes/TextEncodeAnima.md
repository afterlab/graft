# Text encode (Anima)

Encode a prompt for Anima: Qwen3 0.6B hidden states plus the T5 token ids the model's LLM adapter reads. Danbooru tags and natural language both work; (tag:1.5) weights scale the tag's tokens (use larger weights than for SDXL) and \( \) write literal parentheses. A negative prompt is a second encode.

## Inputs

- **Text encoder** (`Clip<anima>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<anima>`)

Node type `graft.core@1.0/TextEncodeAnima`, category `conditioning/text-encode`.
