# Text encode (FLUX.1)

Encode a prompt for FLUX: CLIP-L pooled output plus the T5-XXL sequence padded to max_length tokens (512 for dev, 256 for schnell; auto picks it from the sampler's model). guidance is the distilled guidance value for dev and is ignored by schnell.

## Inputs

- **Text encoder** (`Clip<flux1>`)
- **CLIP-L text** (`String`, default ""): Prompt for CLIP-L (pooled).
- **T5 text** (`String`, default ""): Prompt for T5; empty uses the CLIP-L text.
- **guidance** (`Float`, default 3.5): Distilled guidance (FLUX dev 3.5, Krea dev 4.5, Kontext dev 2.5).
- **max_length** (`String`, default auto, advanced): T5 sequence length. Padding takes part in T5's attention, so this changes the encoding.

## Outputs

- **conditioning** (`Conditioning<flux1>`)

Node type `graft.core@1.0/TextEncodeFlux`, category `conditioning/text-encode`.
