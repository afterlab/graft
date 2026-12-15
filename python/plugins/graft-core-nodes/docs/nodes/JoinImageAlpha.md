# Join image and alpha

Combine an image with an alpha mask (1 = opaque). With background 'none' the pair is kept (the image is resized-free, the mask is resampled to its size); 'colour' or 'image' composes the cut-out onto that background and returns an opaque result. Decontaminate removes the old background colour from soft edges.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`): Alpha: 1 = opaque, 0 = transparent.
- **background** (`String`, default none)
- **colour** (`String`, default #ffffff): Hex colour used when background is 'colour'.
- **background_image** (`Image`, optional): Used when background is 'image'; resampled to the image's size.
- **decontaminate** (`Bool`, default false, advanced): Estimate the foreground colour of soft edges so they carry no halo of the old background.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.core@1.0/JoinImageAlpha`, category `image/blend`.
