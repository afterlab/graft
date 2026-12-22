# Render splat

Pictures of the Gaussians from orbit cameras around their centre: one (`frames` 1) or an orbit of `frames` views turning `turn` degrees about the up axis, as an image batch, the coverage mask and a video. A pure PyTorch rasteriser (CPU or CUDA) that draws by the splat viewer's rules.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **frames** (`Int`, default 1): 1 = a single picture; more = evenly spaced orbit views.
- **width** (`Int`, default 512)
- **height** (`Int`, default 512)
- **yaw** (`Float`, default 0.0): Start angle about the up axis, degrees; 0 looks along the scene's forward axis (where a photo's camera was).
- **pitch** (`Float`, default 0.0): Camera elevation, degrees.
- **turn** (`Float`, default 360.0): Degrees the orbit turns over its frames.
- **FOV** (`Float`, default 40.0): Across the shorter side, degrees.
- **zoom** (`Float`, default 1.0): 1 frames the whole scene; more comes closer.
- **background** (`String`, default #212124)
- **fps** (`Float`, default 24.0, advanced): Frame rate of the video output.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)
- **video** (`Video`)

Node type `graft.mesh3d@1.0/RenderSplat`, category `3d/splat`.
