# Hunyuan3D decode shape

Decode a Hunyuan3D shape latent to a triangle mesh: the ShapeVAE evaluates the shape's field on a cubic grid over [-1.01, 1.01]^3 and marching cubes extracts the surface at the iso level. 256 cells per side is the default; 384 or 512 give finer detail for more time and memory.

## Inputs

- **vae** (`Model<hunyuan3d_vae>`)
- **latent** (`Opaque<graft.mesh3d.hunyuan3d_latent>`)
- **resolution** (`Int`, default 256): Grid cells per side.
- **level** (`Float`, default 0.0, advanced): Iso level of the field (0 = the surface).
- **chunk** (`Int`, default 65536, advanced): Grid points decoded per pass (larger is faster and uses more memory).

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/Hunyuan3DDecodeShape`, category `3d/hunyuan3d`.
