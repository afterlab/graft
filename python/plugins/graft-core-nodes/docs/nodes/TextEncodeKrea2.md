# Text encode (Krea 2)

Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, up to 507 prompt tokens). Plain text: weight markup is removed. Turbo samples at CFG 1, without a negative prompt; Raw reads one at a CFG above 1.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeKrea2`, category `conditioning/text-encode`.
