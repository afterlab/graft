# TRELLIS.2 texture latent

Sample the texture (PBR) latent from the shape latent with the texture flow of the same resolution. The result is denormalised, ready for the texture decoder.

## Inputs

- **flow** (`Model<trellis2>`): A texture flow checkpoint (512 or 1024).
- **conditioning** (`Opaque<graft.mesh3d.trellis2_cond>`)
- **shape** (`Opaque<graft.mesh3d.trellis2_latent>`): The shape latent.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 12)
- **CFG** (`Float`, default 1.0): Classifier-free guidance strength inside the guidance interval (1 = no negative pass).
- **guidance_rescale** (`Float`, default 0.0, advanced): Pulls the guided prediction's spread back towards the conditional one (0 = off).
- **guidance_start** (`Float`, default 0.6, advanced): Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end.
- **guidance_end** (`Float`, default 0.9, advanced)
- **Time warp** (`Float`, default 3.0, advanced): Spends more steps near the noise end (1 = uniform).

## Outputs

- **latent** (`Opaque<graft.mesh3d.trellis2_latent>`)

Node type `graft.mesh3d@1.0/Trellis2TextureLatent`, category `3d/trellis2`.
