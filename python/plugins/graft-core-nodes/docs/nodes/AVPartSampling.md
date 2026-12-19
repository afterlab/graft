# Audio-video part sampling

Sampling settings for one part of a joint audio-video model: its denoise (times the Sampler's; 0 keeps the part as it is while the other part is generated) and, when above 0, its sigma shift. Changes the descriptor only.

## Inputs

- **model** (`Model<A>`)
- **part** (`String`, default audio)
- **denoise** (`Float`, default 1.0)
- **shift** (`Float`, default 0.0, advanced): The part's sigma shift s (0 = the family's).

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/AVPartSampling`, category `sampling/advanced`.
