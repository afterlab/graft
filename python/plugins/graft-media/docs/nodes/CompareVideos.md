# Compare videos

Encode two frame batches as preview videos (as Preview video does) and show them in a compare viewer (wipe or side by side), played in sync by time. fps_b of 0 uses fps for B; each side may carry its own audio.

## Inputs

- **a** (`Image`)
- **b** (`Image`)
- **FPS** (`Float`, default 24.0)
- **FPS B** (`Float`, default 0.0): Frame rate of B; 0 = same as fps.
- **audio_a** (`File<audio/*>`, optional)
- **audio_b** (`File<audio/*>`, optional)
- **mode** (`String`, default wipe)

## Outputs

- **a** (`File<video/*>`)
- **b** (`File<video/*>`)

Node type `graft.media@1.0/CompareVideos`, category `preview/compare`.
