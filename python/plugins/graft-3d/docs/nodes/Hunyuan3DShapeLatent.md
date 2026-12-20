# Hunyuan3D shape latent

Sample the shape latent (4096 tokens) from the image conditioning with the Hunyuan3D 2.1 DiT: flow-matching Euler steps with classifier-free guidance against an all-zero negative.

## Inputs

- **model** (`Model<hunyuan3d>`)
- **conditioning** (`Opaque<graft.mesh3d.hunyuan3d_cond>`)
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 50)
- **CFG** (`Float`, default 5.0): Classifier-free guidance strength (1 = no negative pass).

## Outputs

- **latent** (`Opaque<graft.mesh3d.hunyuan3d_latent>`)

Node type `graft.mesh3d@1.1/Hunyuan3DShapeLatent`, category `3d/hunyuan3d`.
