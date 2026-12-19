# LTX duration from the prompt

Predict how long the shot a prompt describes should last, with the LTX-2.5 duration head (a small file of its own): the prompt's text features go through the model's text connectors, the head gives seconds, and frames is that length at frame_rate, kept within min / max seconds and on the 8n+1 frame grid. Wire frames into Empty LTX-2.5 latent.

## Inputs

- **model** (`Model<ltx2>`): The LTX-2.5 model (its text connectors are used).
- **positive** (`Conditioning<ltx2>`): The encoded prompt (Text encode (LTX-2.5)).
- **Duration head** (`ModelFile<model_patch>`)
- **frame_rate** (`Float`, default 24.0)
- **min_seconds** (`Float`, default 1.0)
- **max_seconds** (`Float`, default 20.0)

## Outputs

- **frames** (`Int`)
- **seconds** (`Float`)

Node type `graft.ltx@1.0/LTXDuration`, category `conditioning/video`.
