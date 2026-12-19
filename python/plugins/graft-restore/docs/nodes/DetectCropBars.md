# Detect crop bars

Find black bars (letterbox or pillarbox) around the footage (ffmpeg cropdetect) and crop them off. The box is the union of what every frame needs, so bars that vary never cut picture. Also outputs the box, so it can be reused. With crop off, frames pass through unchanged.

## Inputs

- **frames** (`Image`)
- **limit** (`Float`, default 0.1): Brightness (0..1) at or below which a pixel counts as black.
- **round** (`Int`, default 2): Round the box to a multiple of this (2 keeps video encoders happy).
- **crop** (`Bool`, default true)

## Outputs

- **frames** (`Image`)
- **x** (`Int`)
- **y** (`Int`)
- **width** (`Int`)
- **height** (`Int`)

Node type `graft.restore@1.0/DetectCropBars`, category `restore/prepass`.
