# YuE2 semantic tokens

Generate the song's semantic codec tokens (25 per second) from a plan; the song ends where the model ends it or at max seconds.

## Inputs

- **model** (`Model<yue2>`)
- **plan** (`Opaque<graft.music.yue2_plan>`)
- **max_seconds** (`Float`, default 360.0): Longest song, in seconds (25 tokens each).
- **guidance** (`Float`, default 0.0, advanced): Classifier-free guidance against the bare instruction; 0 = the model default (1.0, or 1.01 with cot off).
- **temperature** (`Float`, default 1.0, advanced)
- **top_p** (`Float`, default 0.95, advanced)
- **top_k** (`Int`, default 100, advanced)
- **repetition_penalty** (`Float`, default 1.2, advanced)

## Outputs

- **tokens** (`Opaque<graft.music.yue2_tokens>`)

Node type `graft.music@1.0/YuE2Semantic`, category `music/yue2`.
