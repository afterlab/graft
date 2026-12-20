# Reference latent

Add an encoded image (VAE Encode) as one more reference to every entry of a conditioning, for families that edit from references (several in a row make a multi-reference list, in order). Optional boxes (x0, y0, x1, y1 in 0..1) and a description place it in a layout for families that read one. FLUX.2, FLUX 3, Krea 2, Qwen-Image Edit, MOSS-Image and MiniMax H3-Image read them. FLUX.1 Kontext has its own node, FLUX.1 Kontext reference.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **desc** (`String`, default "", advanced): What the reference shows (layout families).
- **src_bbox** (`String`, default "", advanced): The part of the reference meant: x0, y0, x1, y1 in 0..1.
- **tgt_bbox** (`String`, default "", advanced): Where it goes in the output: x0, y0, x1, y1 in 0..1.

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ReferenceLatent`, category `conditioning/guidance`.
