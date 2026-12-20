# FLUX 3 reference image

Size a picture as FLUX 3 takes a reference (diffusers' Flux3ImageProcessor, from BFL's pipeline). one: the only reference of an edit is kept whole: downscaled so its canvas fits under 4 megapixels, then reflect-padded to the 16-pixel grid; generate at the canvas size (width, height) and crop the decoded picture back with the crop outputs. several: each reference of a multi-reference edit is fitted under 1 megapixel and centre-cropped to the grid. Then VAE encode (FLUX.2 VAE for FLUX 3) and Reference latent.

## Inputs

- **image** (`Image`)
- **references** (`String`, default one)

## Outputs

- **image** (`Image`)
- **width** (`Int`)
- **height** (`Int`)
- **crop_x** (`Int`)
- **crop_y** (`Int`)
- **crop_width** (`Int`)
- **crop_height** (`Int`)

Node type `graft.flux2@1.0/Flux3ReferenceImage`, category `image/transform`.
