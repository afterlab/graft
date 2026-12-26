# Fine-tune splat

Go on training a splat on new frames with their cameras, such as camera rings redrawn sharper and re-matted (the second stage of the H3 splat workflow): every frame is used, MCMC grows the Gaussians up to the cap, the centres start at 0.35 of the first run's rate, and the cameras stay as given unless pose_refine is on.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **cameras** (`Opaque<graft.core.cameras>`): The frames' cameras (Solve cameras, or a render's cameras).
- **frames** (`Image`): The frames the cameras belong to, in their order (Solve cameras' frames output).
- **mattes** (`Mask`, optional): The subject's matte per frame (BiRefNet); trained against, and the PSNR is measured in it.
- **steps** (`Int`, default 30000)
- **SH degree** (`Int`, default 1)
- **cap_max** (`Int`, default 650000)
- **alpha_weight** (`Float`, default 0.2)
- **pose_refine** (`Bool`, default false): Gently refine the cameras (rate 5e-5 from step 1,000), for a newly generated ring.
- **seed** (`Int`, default 0)

## Outputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **cameras** (`Opaque<graft.core.cameras>`)
- **views** (`Image`)
- **held-out PSNR** (`Float`)
- **info** (`String`)

Node type `graft.mesh3d@1.0/FinetuneSplat`, category `3d/splat`.
