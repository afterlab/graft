# Text encode (Wan)

Encode a prompt for Wan with umT5-XXL (the release recipe: HTML entities decoded, whitespace collapsed, at most 512 tokens, padding zeroed). Plain text: weight markup is removed. The Wan templates use the release's negative prompt.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeWan`, category `conditioning/text-encode`.
