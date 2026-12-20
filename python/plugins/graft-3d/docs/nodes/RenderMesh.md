# Render mesh preview

Render a quick preview of a mesh: one poster (`frames` 1) or a turntable of `frames` views around the up axis, as an image batch plus the coverage mask. Two-sided Lambert shading over the base colour texture, vertex colours or material colour; a preview, not a physically based render.

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **frames** (`Int`, default 1): 1 = a single poster; more = evenly spaced turntable views.
- **width** (`Int`, default 512)
- **height** (`Int`, default 512)
- **yaw** (`Float`, default 30.0): Start angle around the up axis, degrees.
- **pitch** (`Float`, default 20.0): Camera elevation, degrees.
- **FOV** (`Float`, default 35.0, advanced)
- **background** (`String`, default #212124)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.mesh3d@1.0/RenderMesh`, category `3d/mesh`.
