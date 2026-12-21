# Direct3D-V3 refine mesh

Resample a coarse mesh at high detail, guided by a picture of the same object from the same view: the mesh is voxelised into occupied 8^3 patches, the sparse DiT predicts their SDF from noise in a few steps (x0 prediction with guidance), sparse marching cubes and hole filling give the surface, and each stage of the cascade (512, 1024, 1536 cells per side) refines the last one's surface. The coarse mesh (TRELLIS.2's, or any mesh aligned with the picture: y up, its front towards the viewer) sets the shape; the picture sets the detail, and a white clay render or a normal map of it gives more relief than the photo. The mesh comes out y-up in the unit cube.

## Inputs

- **model** (`Model<direct3d_v3>`)
- **image** (`Image`): The reference picture, from the coarse mesh's front view.
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. background: 1 = background.
- **mesh** (`Opaque<graft.mesh3d.mesh>`): The coarse mesh, aligned with the picture.
- **resolution** (`Int`, default 1024): The last stage of the cascade: 512 runs one stage, 1024 two, 1536 all three.
- **seed** (`Seed`, default {"mode": "fixed", "value": 2026})
- **Steps 512** (`Int`, default 15, advanced): Sampling steps of the 512 stage.
- **Steps 1024** (`Int`, default 15): Sampling steps of the 1024 stage.
- **Steps 1536** (`Int`, default 15, advanced): Sampling steps of the 1536 stage.
- **CFG 512** (`Float`, default 4.0, advanced): Guidance of the 512 stage against an empty picture (1 = no negative pass).
- **CFG 1024** (`Float`, default 4.0): Guidance of the 1024 stage against an empty picture (1 = no negative pass).
- **CFG 1536** (`Float`, default 4.0, advanced): Guidance of the 1536 stage against an empty picture (1 = no negative pass).
- **cfg_start** (`Float`, default 0.1, advanced): Guidance applies while the time t (0 = noise, 1 = done) is above start and below end (from the beginning when start is 0); every stage.
- **cfg_end** (`Float`, default 0.9, advanced)
- **max_tokens** (`Int`, default 150000, advanced): Most occupied patches a stage takes; above it the mesh is shrunk in the grid until it fits (less detail, less memory).
- **target_faces** (`Int`, default 2000000): Simplify the result to at most this many triangles; 0 = keep all.

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/Direct3DV3Refine`, category `3d/direct3d`.
