# Trim video

Keep a part of a video: from start to end, in frames or in seconds (end 0 = to the end of the clip). Audio is cut to the same span.

## Inputs

- **video** (`Video`)
- **unit** (`String`, default frames)
- **start** (`Float`, default 0.0): First kept frame (or second).
- **end** (`Float`, default 0.0): End of the kept part, exclusive; 0 = to the end.

## Outputs

- **video** (`Video`)
- **frame_count** (`Int`)

Node type `graft.media@1.0/TrimVideo`, category `video`.
