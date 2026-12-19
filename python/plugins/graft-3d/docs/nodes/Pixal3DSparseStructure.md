# Pixal3D sparse structure

Sample the coarse occupancy of the object, aligned with the prompt's pixels: the sparse-structure flow denoises a 16^3 latent conditioned on the back-projected features, TRELLIS's decoder turns it into 64^3 occupancy, max-pooled to `resolution` (32, as the release).

## Inputs

- **flow** (`Model<pixal3d>`): The Pixal3D sparse-structure flow.
- **decoder** (`Model<trellis2>`): The TRELLIS sparse-structure decoder (Load TRELLIS.2 model).
- **encoder** (`Model<pixal3d_encoder>`)
- **prompt** (`Opaque<graft.mesh3d.pixal3d_prompt>`)
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 12)
- **CFG** (`Float`, default 7.5): Classifier-free guidance strength inside the guidance interval (1 = no negative pass).
- **guidance_rescale** (`Float`, default 0.7, advanced): Pulls the guided prediction's spread back towards the conditional one (0 = off).
- **guidance_start** (`Float`, default 0.6, advanced): Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end.
- **guidance_end** (`Float`, default 1.0, advanced)
- **Time warp** (`Float`, default 5.0, advanced): Spends more steps near the noise end (1 = uniform).
- **resolution** (`Int`, default 32): Grid of the occupied cells (32 in the release).
- **image_size** (`Int`, default 0, advanced): Encoder input size in px (0 = the release's for this stage: 512, or 1024 for the 1024 stages).
- **upsample** (`Int`, default 0, advanced): NAF feature map size in px (0 = the release's for this stage); a multiple of image_size / 16.

## Outputs

- **voxels** (`Opaque<graft.mesh3d.voxels>`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/Pixal3DSparseStructure`, category `3d/pixal3d`.
