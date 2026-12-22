# Image to splat (FLiTo)

Turn a picture of one object into 3D Gaussians with Apple FLiTo in one step: the object (cut out by the mask) is centred in a 518 x 518 square, FLiTo generates LiTo's latent tokens from noise of the seed, and LiTo's decoders place 64 Gaussians with view-dependent colour (spherical harmonics of degree 3) in every occupied cell of a 64^3 grid, about 870,000 for an object. The splat is in OpenGL axes: y up, the picture's camera in front (+z), the object inside [-1, 1]^3. The back is guessed.

## Inputs

- **model** (`Model<flito>`)
- **image** (`Image`): One picture of one object.
- **mask** (`Mask`): The object's alpha (1 = object): Remove background gives it, or Load image reads it from a PNG's transparency. FLiTo sees the object on black.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **fill_ratio** (`Float`, default 0.8, advanced): How much of the square the object fills; the square is centred on the picture's centre, so keep the object near it.
- **occupancy_threshold** (`Float`, default 0.5, advanced): How sure the model must be that a cell of the 64^3 grid belongs to the object; lower keeps more cells.

## Outputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/ImageToSplatFLiTo`, category `3d/splat`.
