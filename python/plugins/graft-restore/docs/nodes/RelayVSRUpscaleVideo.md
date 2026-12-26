# RelayVSR upscale video

Upscale a video clip 4x or 2x (as the model files are) with RelayVSR in one streaming pass: the reference model makes one reference frame every window - 1 frames and at the last frame, the decoder reconstructs every frame between two references from the frame and its predecessor. scale resizes the result below the native factor. Frame rate and audio are kept.

A frame that needs more memory than the card has free runs in overlapping parts, one after the other. Nothing has to be set for it: Graft does it when the whole frame did not fit, and the log says so.

## Inputs

- **model** (`Model<relayvsr>`)
- **decoder** (`Model<relayvsr_decoder>`)
- **video** (`Video`)
- **window** (`Int`, default 16): Frames from one reference to the next, both included (the release's 16 = a reference every 15 frames); larger leaves more frames to the decoder alone.
- **Window blend** (`Int`, default 4, advanced): Frames after each reference over which the old detail fades into the new one, so that texture does not jump there (0 = off, as the release).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **scale** (`Float`, default 0.0, advanced): Output size as a multiple of the input, at most the model's native factor (0 = native: 4 or 2).
- **detail** (`Float`, default 1.0, advanced): How much of the detail the decoder adds to the bicubic upscale of each frame is kept (1 = all, as the release).

## Outputs

- **video** (`Video`)

Node type `graft.restore@1.2/RelayVSRUpscaleVideo`, category `restore/relayvsr`.
