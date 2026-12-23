# Train splat

3D Gaussians fitted to frames with known cameras: MCMC 3DGS (Gaussians relocated and added up to a cap, positions nudged by noise) with antialiasing, a silhouette loss against the mattes, opacity and scale regularisation and pose refinement, started from Solve cameras' seed points; every 12th frame is held out for a PSNR. The result stands upright with the first camera in front, and the refined cameras come out in the same frame. A pure-PyTorch rasteriser; the frames are read from disk one at a time.

## Inputs

- **cameras** (`Opaque<graft.core.cameras>`): The frames' cameras (Solve cameras, or a render's cameras).
- **frames** (`Image`): The frames the cameras belong to, in their order (Solve cameras' frames output).
- **mattes** (`Mask`, optional): The subject's matte per frame (BiRefNet); trained against, and the PSNR is measured in it.
- **steps** (`Int`, default 30000): 6,000 for a coarse proxy, 30,000 for a full run.
- **SH degree** (`Int`, default 1): Spherical-harmonic degree; 1 keeps generated videos' small view inconsistencies from turning into blotches.
- **cap_max** (`Int`, default 450000): Gaussians at most.
- **alpha_weight** (`Float`, default 0.15): Weight of the silhouette loss.
- **pose_refine** (`Bool`, default true): Refine the cameras while training (from step 500).
- **antialiased** (`Bool`, default true): Mip-Splatting's 2D filter with its opacity compensation.
- **all_frames** (`Bool`, default false): Also train on the frames between the solved ones (their cameras placed between).
- **seed** (`Int`, default 0)
- **opacity_reg** (`Float`, default 0.01, advanced)
- **scale_reg** (`Float`, default 0.01, advanced)

## Outputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **cameras** (`Opaque<graft.core.cameras>`)
- **views** (`Image`)
- **held-out PSNR** (`Float`)
- **info** (`String`)

Node type `graft.mesh3d@1.0/TrainSplat`, category `3d/splat`.
