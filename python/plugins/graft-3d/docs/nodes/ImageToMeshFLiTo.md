# Image to mesh (FLiTo)

Turn a picture of one object into a triangle mesh with Apple FLiTo in one step: as Image to splat (FLiTo), then LiTo's mesh decoder gives an SDF on a 256^3 grid around the occupied cells and FlexiCubes makes its surface; each vertex takes the colour of its nearest Gaussians. The mesh is dense (about a million faces for an object; Clean up mesh can simplify it), y up with the picture's camera in front, the object inside [-1, 1]^3, so it stands upright in a GLB. Needs a folder with the mesh decoders.

## Inputs

- **model** (`Model<flito>`)
- **image** (`Image`): One picture of one object.
- **mask** (`Mask`): The object's alpha (1 = object): Remove background gives it, or Load image reads it from a PNG's transparency. FLiTo sees the object on black.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **fill_ratio** (`Float`, default 0.8, advanced): How much of the square the object fills; the square is centred on the picture's centre, so keep the object near it.
- **occupancy_threshold** (`Float`, default 0.5, advanced): How sure the model must be that a cell of the 64^3 grid belongs to the object; lower keeps more cells.

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/ImageToMeshFLiTo`, category `3d/mesh`.
