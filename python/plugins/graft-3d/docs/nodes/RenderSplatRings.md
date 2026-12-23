# Render splat camera rings

Pictures of a trained splat along its cameras: one ring per video the cameras came from (resampled to ring_length frames), and a close orbit of the head and upper body that waves from -15 to +25 degrees, for redrawing sharper and fine-tuning on. Rings past the last are its first frame. The rings' cameras come out for Fine-tune splat.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **cameras** (`Opaque<graft.core.cameras>`): The trained splat's cameras (Train splat's cameras output).
- **width** (`Int`, default 768)
- **height** (`Int`, default 1152)
- **ring_length** (`Int`, default 124): Frames per ring.
- **head_ring** (`Bool`, default true): Add the close, waving orbit of the head and upper body.

## Outputs

- **ring_1** (`Image`)
- **ring_2** (`Image`)
- **ring_3** (`Image`)
- **ring_4** (`Image`)
- **ring_5** (`Image`)
- **ring_6** (`Image`)
- **frames** (`Image`)
- **cameras** (`Opaque<graft.core.cameras>`)

Node type `graft.mesh3d@1.0/RenderSplatRings`, category `3d/splat`.
