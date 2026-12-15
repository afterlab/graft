# Text encode (Krea 2)

Encode a prompt for Krea 2 with its Qwen3-VL-4B text encoder (the release's template, 12 tapped layers, up to 507 prompt tokens). Plain text: weight markup is removed. Turbo samples without guidance; a negative prompt is read when guidance is above 0 (Raw).

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeKrea2`, category `conditioning/text-encode`.
