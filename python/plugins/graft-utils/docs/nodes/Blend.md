# Blend images

Blend the whole of image B over image A with a blend mode and an opacity, in float. B is resized to A with Lanczos when the sizes differ; a batch of one repeats against a longer batch. To place a smaller image at a position or through a mask, use Paste image.

## Inputs

- **image A** (`Image`)
- **image B** (`Image`)
- **blend mode** (`String`, default normal)
- **opacity** (`Float`, default 1.0): 0 (only the first image) to 1.

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.1/Blend`, category `image/blend`.
