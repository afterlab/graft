# Dissolve

Transition from the first image to the second through random pixels (or blocks of `grain` pixels): at amount 0 the result is the first image, at 1 the second. `softness` widens the fade of each pixel. A second image of another size is resized to the first.

## Inputs

- **image** (`Image`)
- **other** (`Image`)
- **amount** (`Float`, default 0.5): How far the transition is, 0 (first image) to 1 (second image).
- **grain** (`Int`, default 1): Size of one dissolving block in pixels.
- **softness** (`Float`, default 0.0)
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/Dissolve`, category `image/effects`.
