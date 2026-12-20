# Frame guide

Add a guide to a list for a video model: a picture (or several consecutive frames) at a frame of the clip. Keyframe: the clip passes through it there (frame 0 = first frame, -1 = last frame). Reference: an identity or style picture, not a frame of the clip. Control: a control frame (pose, depth) at that frame.

## Inputs

- **guides** (`Opaque<graft.core.frame_guides>`, optional): Guides to add to (none: a new list).
- **image** (`Image`): One picture, or a batch of consecutive frames starting at the frame index.
- **frame_index** (`Int`, default 0): Pixel frame; negative counts from the end.
- **strength** (`Float`, default 1.0): How closely the clip keeps to the guide, 0 to 1.
- **role** (`String`, default keyframe)

## Outputs

- **guides** (`Opaque<graft.core.frame_guides>`)

Node type `graft.core@1.0/FrameGuide`, category `video`.
