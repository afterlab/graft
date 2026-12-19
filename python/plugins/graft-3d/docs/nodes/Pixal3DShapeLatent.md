# Pixal3D shape latent

Sample the TRELLIS.2 shape latent on the occupied cells with a Pixal3D shape flow: 512 on the 32^3 sparse structure, 1024 on the upsampled cells of a 512 shape (64^3 to 96^3). The result is denormalised, ready for the TRELLIS.2 shape decoder.

## Inputs

- **flow** (`Model<pixal3d>`): A Pixal3D shape flow (512 or 1024).
- **encoder** (`Model<pixal3d_encoder>`)
- **prompt** (`Opaque<graft.mesh3d.pixal3d_prompt>`)
- **voxels** (`Opaque<graft.mesh3d.voxels>`)
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 12)
- **CFG** (`Float`, default 7.5): Classifier-free guidance strength inside the guidance interval (1 = no negative pass).
- **guidance_rescale** (`Float`, default 0.5, advanced): Pulls the guided prediction's spread back towards the conditional one (0 = off).
- **guidance_start** (`Float`, default 0.6, advanced): Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end.
- **guidance_end** (`Float`, default 1.0, advanced)
- **Time warp** (`Float`, default 3.0, advanced): Spends more steps near the noise end (1 = uniform).
- **image_size** (`Int`, default 0, advanced): Encoder input size in px (0 = the release's for this stage: 512, or 1024 for the 1024 stages).
- **upsample** (`Int`, default 0, advanced): NAF feature map size in px (0 = the release's for this stage); a multiple of image_size / 16.

## Outputs

- **latent** (`Opaque<graft.mesh3d.trellis2_latent>`)

Node type `graft.mesh3d@1.0/Pixal3DShapeLatent`, category `3d/pixal3d`.
