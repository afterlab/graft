# LTX guidance

LTX-2 guidance for the dev model (the Sampler's CFG is the video's): spatio-temporal guidance (one more pass with the self-attention of the listed blocks perturbed), modality guidance (one more pass with the audio and video streams cut apart) and the audio's own CFG. The release defaults: CFG 3, STG 1 at block 28, modality 3, audio CFG 7.

## Inputs

- **model** (`Model<A>`)
- **stg** (`Float`, default 1.0): Video STG scale (0 off).
- **modality** (`Float`, default 3.0): Video modality scale (1 off).
- **audio_cfg** (`Float`, default 7.0): Audio CFG (0: the Sampler's CFG).
- **audio_stg** (`Float`, default 1.0)
- **audio_modality** (`Float`, default 3.0)
- **stg_blocks** (`String`, default 28, advanced): Blocks perturbed by STG, comma separated (0-47).

## Outputs

- **model** (`Model<A>`)

Node type `graft.ltx@1.0/LTXGuidance`, category `sampling/guidance`.
