# Compare audio

Put two audio clips in the viewer for A/B listening. With match loudness on, B is scaled to A's integrated loudness so the comparison is not decided by volume. Both are shown at the shorter one's channel layout.

## Inputs

- **a** (`Audio`)
- **b** (`Audio`)
- **match_loudness** (`Bool`, default true)

## Outputs

- **a** (`File<audio/*>`)
- **b** (`File<audio/*>`)

Node type `graft.media@1.0/CompareAudio`, category `preview/compare`.
