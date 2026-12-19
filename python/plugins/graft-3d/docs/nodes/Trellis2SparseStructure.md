# TRELLIS.2 sparse structure

Sample the coarse occupancy of the object: the sparse-structure flow denoises a 16^3 latent, the decoder turns it into 64^3 occupancy, max-pooled to `resolution` (32 for the 512 stages, 64 for 1024).

## Inputs

- **flow** (`Model<trellis2>`): The sparse-structure flow checkpoint.
- **decoder** (`Model<trellis2>`): The sparse-structure decoder checkpoint.
- **conditioning** (`Opaque<graft.mesh3d.trellis2_cond>`)
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 12)
- **CFG** (`Float`, default 7.5): Classifier-free guidance strength inside the guidance interval (1 = no negative pass).
- **guidance_rescale** (`Float`, default 0.7, advanced): Pulls the guided prediction's spread back towards the conditional one (0 = off).
- **guidance_start** (`Float`, default 0.6, advanced): Guidance applies while the flow time t (1 = noise, 0 = done) is between start and end.
- **guidance_end** (`Float`, default 1.0, advanced)
- **Time warp** (`Float`, default 5.0, advanced): Spends more steps near the noise end (1 = uniform).
- **resolution** (`Int`, default 32): Grid of the occupied cells: 32 (512 output) or 64 (1024).

## Outputs

- **voxels** (`Opaque<graft.mesh3d.voxels>`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/Trellis2SparseStructure`, category `3d/trellis2`.
