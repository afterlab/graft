# Deep shrink (SD 1.x, SDXL)

Render an SD UNet (SD 1.5, SDXL) above its native size in one pass: for the first part of the run the features after one input block are downscaled, so the deep blocks lay out one subject at the size they know, and are scaled back up on the way out. A factor of 1 leaves the model unchanged.

## Inputs

- **model** (`Model<A>`)
- **block** (`Int`, default 3): Input block (skip output) after which to shrink: 0 is conv_in; 3 is the first downsampler of SD 1.5 and SDXL.
- **factor** (`Float`, default 2.0)
- **start_percent** (`Float`, default 0.0): Run progress where shrinking starts.
- **end_percent** (`Float`, default 0.35): Run progress where it stops.
- **after_skip** (`Bool`, default true, advanced): Keep that block's own skip output at full size (only what the next block reads is shrunk).
- **downscale_method** (`String`, default bicubic, advanced)
- **upscale_method** (`String`, default bicubic, advanced)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/DeepShrink`, category `sampling/resolution`.
