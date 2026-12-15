# FLUX.2 guidance

Set the distilled guidance value of every entry of a FLUX.2 conditioning (dev embeds it in the transformer; the default is 4; klein ignores it). Leave the sampler's CFG at 1.

## Inputs

- **conditioning** (`Conditioning<flux2>`)
- **guidance** (`Float`, default 4.0)

## Outputs

- **conditioning** (`Conditioning<flux2>`)

Node type `graft.flux2@1.0/Flux2Guidance`, category `conditioning/guidance`.
